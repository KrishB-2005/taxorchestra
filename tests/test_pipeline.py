"""End-to-end and unit coverage.

Every test runs on the `fixture` provider, so the suite needs no API key and
costs nothing. The form itself is real: tests that touch the 1040 skip when it
has not been fetched, rather than vendoring a government PDF into the repo.
"""

from __future__ import annotations

import io
import time
import urllib.error
from decimal import Decimal
from pathlib import Path

import pytest
import typer
from pypdf import PdfWriter

from taxorchestra import cli
from taxorchestra.agents.extraction import AnyDocument, ExtractionAgent
from taxorchestra.agents.mapping import FormMappingAgent
from taxorchestra.agents.orchestrator import _STATUS_KEY, Orchestrator
from taxorchestra.agents.validation import ValidationAgent
from taxorchestra.cache.store import MemoryCache, SQLiteCache
from taxorchestra.forms import acroform
from taxorchestra.forms.render import render_values
from taxorchestra.knowledge.store import BM25Store
from taxorchestra.llm.client import FixtureClient
from taxorchestra.models import (
    W2,
    Address,
    FilingStatus,
    Form1099INT,
    Severity,
    Taxpayer,
)
from taxorchestra.returns import compute_return
from taxorchestra.samples import (
    SAMPLE_1099INT,
    SAMPLE_SSN,
    SAMPLE_W2,
    write_1099int_pdf,
    write_sample_documents,
    write_text_pdf,
    write_w2_pdf,
)
from taxorchestra.taxdata import ordinary_income_tax, standard_deduction

TEMPLATE = Path("data/forms/f1040.pdf")

requires_form = pytest.mark.skipif(
    not TEMPLATE.exists(),
    reason="blank 1040 not present — run `taxorchestra fetch-form`",
)

# The IRS numbers the five filing statuses 1-5 in each checkbox's own export
# value, in the order they are printed. That numbering is part of the form, not
# something this project derived, so it says which box is which without leaning
# on our geometry or on field names, two of which (`c1_8[0]`) are shared by a
# pair of different boxes.
STATUS_EXPORT_VALUE = {
    FilingStatus.SINGLE: "1",
    FilingStatus.MARRIED_JOINTLY: "2",
    FilingStatus.MARRIED_SEPARATELY: "3",
    FilingStatus.HEAD_OF_HOUSEHOLD: "4",
    FilingStatus.QUALIFYING_SURVIVING_SPOUSE: "5",
}


@pytest.fixture
def taxpayer() -> Taxpayer:
    return Taxpayer(
        first_name="Dana",
        last_name="Whitfield",
        ssn=SAMPLE_SSN,
        address=Address(
            street="418 Larkspur Lane",
            city="Silver Spring",
            state="MD",
            zip_code="20910",
        ),
        filing_status=FilingStatus.SINGLE,
    )


# ---------------------------------------------------------------------------
# Tax computation
# ---------------------------------------------------------------------------


class TestTaxComputation:
    def test_brackets_are_marginal_not_flat(self) -> None:
        """A dollar over a threshold is taxed at the new rate, not the whole sum."""
        just_under = ordinary_income_tax(Decimal("11925"), FilingStatus.SINGLE)
        just_over = ordinary_income_tax(Decimal("11926"), FilingStatus.SINGLE)
        assert just_under == Decimal("1193")  # 11,925 * 10%, rounded
        assert just_over - just_under < Decimal("1")

    def test_zero_and_negative_income_owe_nothing(self) -> None:
        assert ordinary_income_tax(Decimal("0"), FilingStatus.SINGLE) == 0
        assert ordinary_income_tax(Decimal("-500"), FilingStatus.SINGLE) == 0

    def test_married_jointly_pays_less_than_single_on_equal_income(self) -> None:
        income = Decimal("120000")
        assert ordinary_income_tax(income, FilingStatus.MARRIED_JOINTLY) < (
            ordinary_income_tax(income, FilingStatus.SINGLE)
        )

    def test_known_bracket_walk(self) -> None:
        """77,984 single: 10% to 11,925, 12% to 48,475, 22% on the rest."""
        expected = (
            Decimal("11925") * Decimal("0.10")
            + (Decimal("48475") - Decimal("11925")) * Decimal("0.12")
            + (Decimal("77984") - Decimal("48475")) * Decimal("0.22")
        ).quantize(Decimal("1"))
        assert ordinary_income_tax(Decimal("77984"), FilingStatus.SINGLE) == expected


class TestReturnComputation:
    def test_wages_and_interest_flow_to_agi(self, taxpayer: Taxpayer) -> None:
        result = compute_return(taxpayer, [SAMPLE_W2, SAMPLE_1099INT])
        assert result.value("wages_w2_box1") == Decimal("92450")
        assert result.value("interest_taxable") == Decimal("1284")
        assert result.value("total_income") == Decimal("93734")
        assert result.value("adjusted_gross_income") == Decimal("93734")

    def test_tax_exempt_interest_is_reported_but_not_taxed(
        self, taxpayer: Taxpayer
    ) -> None:
        muni = Form1099INT(
            payer_name="Municipal Fund",
            payer_tin="00-1111111",
            interest_income=Decimal("0"),
            tax_exempt_interest=Decimal("5000"),
        )
        result = compute_return(taxpayer, [muni])
        assert result.value("interest_tax_exempt") == Decimal("5000")
        assert result.value("total_income") == Decimal("0")

    def test_taxable_income_floors_at_zero(self, taxpayer: Taxpayer) -> None:
        tiny = W2(
            employer_name="Part Time Co",
            employer_ein="00-2222222",
            employee_ssn=SAMPLE_SSN,
            wages=Decimal("1000"),
            federal_income_tax_withheld=Decimal("0"),
        )
        result = compute_return(taxpayer, [tiny])
        assert result.value("taxable_income") == Decimal("0")
        assert result.value("tax_total") == Decimal("0")

    def test_refund_and_owed_are_mutually_exclusive(self, taxpayer: Taxpayer) -> None:
        over_withheld = W2(
            employer_name="Generous Withholding Inc",
            employer_ein="00-3333333",
            employee_ssn=SAMPLE_SSN,
            wages=Decimal("50000"),
            federal_income_tax_withheld=Decimal("20000"),
        )
        result = compute_return(taxpayer, [over_withheld])
        assert result.value("refund_overpaid") > 0
        assert result.value("amount_owed") == 0

    def test_every_line_derives_from_the_lines_as_printed(
        self, taxpayer: Taxpayer
    ) -> None:
        """The form must agree with itself.

        Caught by running the TypeScript port of this module against the same
        inputs and getting a different answer: `add()` used to return the
        unrounded value, so line 16 was the tax on a taxable income carrying
        cents that line 15 never showed. Off by a dollar, and invisible unless
        you recompute from the printed figures.
        """
        result = compute_return(taxpayer, [SAMPLE_W2, SAMPLE_1099INT])

        assert result.value("total_income") == (
            result.value("wages_total")
            + result.value("interest_taxable")
            + result.value("dividends_ordinary")
        )
        assert result.value("taxable_income") == (
            result.value("adjusted_gross_income") - result.value("deduction_total")
        )
        assert result.value("tax_computed") == ordinary_income_tax(
            result.value("taxable_income"), taxpayer.filing_status
        )
        assert result.value("amount_owed") == (
            result.value("tax_total") - result.value("payments_total")
        )

    def test_standard_deduction_matches_filing_status(self, taxpayer: Taxpayer) -> None:
        result = compute_return(taxpayer, [SAMPLE_W2])
        assert result.value("deduction_standard_or_itemized") == standard_deduction(
            FilingStatus.SINGLE
        )


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


class TestExtraction:
    def test_reads_a_w2_from_the_pdf_text_layer(self, tmp_path: Path) -> None:
        path = write_w2_pdf(tmp_path / "w2.pdf", SAMPLE_W2)
        result = ExtractionAgent().extract(path)
        assert isinstance(result.document, W2)
        assert result.document.wages == SAMPLE_W2.wages
        assert result.document.federal_income_tax_withheld == Decimal("11894.00")
        assert result.document.employee_ssn == SAMPLE_SSN
        assert "text layer" in (result.notes or "")

    def test_reads_a_1099int(self, tmp_path: Path) -> None:
        path = write_1099int_pdf(tmp_path / "int.pdf", SAMPLE_1099INT)
        result = ExtractionAgent().extract(path)
        assert isinstance(result.document, Form1099INT)
        assert result.document.interest_income == Decimal("1284.37")

    def test_classifies_by_content_not_filename(self, tmp_path: Path) -> None:
        misleading = write_1099int_pdf(tmp_path / "definitely-a-w2.pdf", SAMPLE_1099INT)
        result = ExtractionAgent().extract(misleading)
        assert isinstance(result.document, Form1099INT)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_clean_return_passes(self, taxpayer: Taxpayer) -> None:
        documents = [SAMPLE_W2, SAMPLE_1099INT]
        report = ValidationAgent(BM25Store()).validate(
            compute_return(taxpayer, documents), documents
        )
        assert report.ok
        assert report.errors == []

    def test_catches_a_tampered_total(self, taxpayer: Taxpayer) -> None:
        """The check that exists to catch an invented number."""
        result = compute_return(taxpayer, [SAMPLE_W2])
        for line in result.lines:
            if line.semantic_key == "taxable_income":
                line.value = Decimal("1")  # as if a model had made it up

        report = ValidationAgent(BM25Store()).validate(result, [SAMPLE_W2])
        assert not report.ok
        assert any(i.semantic_key == "taxable_income" for i in report.errors)
        assert all(i.citation for i in report.errors)

    def test_flags_an_ssn_mismatch(self, taxpayer: Taxpayer) -> None:
        wrong = SAMPLE_W2.model_copy(update={"employee_ssn": "900-99-9999"})
        report = ValidationAgent(BM25Store()).validate(
            compute_return(taxpayer, [wrong]), [wrong]
        )
        assert not report.ok
        assert any("does not match" in i.message for i in report.errors)

    def test_warns_that_self_employment_tax_is_not_computed(
        self, taxpayer: Taxpayer
    ) -> None:
        from taxorchestra.models import Form1099NEC

        nec = Form1099NEC(
            payer_name="Contract Client LLC",
            payer_tin="00-4444444",
            nonemployee_compensation=Decimal("18000"),
        )
        report = ValidationAgent(BM25Store()).validate(
            compute_return(taxpayer, [nec]), [nec]
        )
        assert report.ok  # a warning, not an error
        assert any(i.severity is Severity.WARNING for i in report.issues)


class TestKnowledgeRetrieval:
    def test_retrieval_is_relevant(self) -> None:
        hits = BM25Store().search("qualified dividends exceed ordinary dividends", k=1)
        assert hits and hits[0].rule.rule_id == "dividends-3a-3b"

    def test_retrieval_is_deterministic(self) -> None:
        store = BM25Store()
        query = "taxable income line 15"
        assert [h.rule.rule_id for h in store.search(query)] == [
            h.rule.rule_id for h in store.search(query)
        ]


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


class TestCache:
    def test_a_catalog_cached_by_an_older_mapper_is_not_served(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The form's digest cannot know the code that read it was fixed."""
        from taxorchestra.cache import store

        cache = SQLiteCache(tmp_path / "cache.sqlite")
        cache.put("digest", {"mappings": ["resolved by the old mapper"]})
        assert cache.get("digest") is not None

        monkeypatch.setattr(store, "CACHE_SCHEMA_VERSION", store.CACHE_SCHEMA_VERSION + 1)
        assert cache.get("digest") is None

    def test_sqlite_round_trips(self, tmp_path: Path) -> None:
        cache = SQLiteCache(tmp_path / "c.sqlite")
        cache.put("key", {"a": 1})
        assert cache.get("key") == {"a": 1}
        assert cache.get("absent") is None

    def test_sqlite_overwrites_rather_than_duplicating(self, tmp_path: Path) -> None:
        cache = SQLiteCache(tmp_path / "c.sqlite")
        cache.put("key", {"v": 1})
        cache.put("key", {"v": 2})
        assert cache.get("key") == {"v": 2}


class TestExtractionLimits:
    @pytest.mark.parametrize("filler", [" " * 300_000, "box 1 " * 60_000, "box 1: $" * 40_000])
    def test_padding_cannot_stall_the_patterns(self, tmp_path: Path, filler: str) -> None:
        """Seconds, not minutes: the patterns backtrack over whatever is repeated."""
        path = write_text_pdf(tmp_path / "x.pdf", [(f"Form W-2 box 1:{filler}x", 12)])
        started = time.perf_counter()
        with pytest.raises(ValueError, match="did not yield|too much text"):
            ExtractionAgent().extract(path)
        assert time.perf_counter() - started < 10

    def test_a_long_document_is_refused_rather_than_cut_short(self, tmp_path: Path) -> None:
        """Cutting at the limit once read $11,894 of withholding as $118."""
        lines = [("Form 1099-INT", 12), ("Payer: P", 12), ("Payer TIN: 00-1", 12)]
        lines += [("Box 1 - Interest income: 5.00", 12), ("x " * 9_990, 12)]
        lines += [("Box 4 - Federal income tax withheld: 11,894.00", 12)]
        with pytest.raises(ValueError, match="too much text"):
            ExtractionAgent().extract(write_text_pdf(tmp_path / "x.pdf", lines))


class TestOneDocumentPerFile:
    @staticmethod
    def _merge(out: Path, *parts: Path) -> Path:
        writer = PdfWriter()
        for part in parts:
            writer.append(str(part))
        writer.write(str(out))
        return out

    def test_different_documents_are_refused(self, tmp_path: Path) -> None:
        """Blended, the W-2's wages were filed as the 1099's interest."""
        w2 = write_w2_pdf(tmp_path / "w2.pdf", SAMPLE_W2)
        interest = write_1099int_pdf(tmp_path / "int.pdf", SAMPLE_1099INT)
        raise_ = SAMPLE_W2.model_copy(update={"wages": Decimal("10000")})
        second = write_w2_pdf(tmp_path / "second.pdf", raise_)
        for parts in ((w2, interest), (interest, w2), (w2, second)):
            merged = self._merge(tmp_path / "merged.pdf", *parts)
            with pytest.raises(ValueError, match="more than one document"):
                ExtractionAgent().extract(merged)

    def test_copies_of_one_document_are_fine(self, tmp_path: Path) -> None:
        w2 = write_w2_pdf(tmp_path / "w2.pdf", SAMPLE_W2)
        merged = self._merge(tmp_path / "copies.pdf", w2, w2, w2)
        assert ExtractionAgent().extract(merged).document == SAMPLE_W2

    def test_a_label_that_mentions_box_1_is_not_a_second_document(self, tmp_path: Path) -> None:
        lines = [
            "Form 1099-DIV",
            "Payer: P",
            "Payer TIN: 00-1",
            "Box 1a - Total ordinary dividends: 1,000.00",
            "Box 1b - Qualified dividends (part of box 1a): 600.00",
            "Box 1a - Total ordinary dividends: 1000",
        ]
        path = write_text_pdf(tmp_path / "div.pdf", [(line, 12) for line in lines])
        record = ExtractionAgent().extract(path).document
        assert (record.ordinary_dividends, record.qualified_dividends) == (1000, 600)


class TestScans:
    """No text layer, so nothing says which form it is until the model looks."""

    class Reader:
        name = "stub"

        def __init__(self, answer: AnyDocument) -> None:
            self.answer = answer

        def parse(self, *, schema: type, **_: object) -> AnyDocument:
            assert schema is AnyDocument
            return self.answer

    def test_the_model_says_which_form_it_is(self, tmp_path: Path) -> None:
        scan = write_text_pdf(tmp_path / "scan.pdf", [("", 12)])
        reader = self.Reader(AnyDocument(form="1099-int", form_1099_int=SAMPLE_1099INT))
        assert ExtractionAgent(reader).extract(scan).document == SAMPLE_1099INT

    @pytest.mark.parametrize(
        "answer", [AnyDocument(form="other"), AnyDocument(form="1099-int", w2=SAMPLE_W2)]
    )
    def test_anything_else_is_refused(self, tmp_path: Path, answer: AnyDocument) -> None:
        scan = write_text_pdf(tmp_path / "scan.pdf", [("", 12)])
        with pytest.raises(ValueError, match="not a W-2 or 1099"):
            ExtractionAgent(self.Reader(answer)).extract(scan)


class TestFetchForm:
    """The IRS replaces f1040.pdf with the next year's form every December."""

    @pytest.fixture
    def irs(self, monkeypatch):
        """Stand in for irs.gov: url suffix -> the year printed on the form."""
        published: dict[str, int] = {}

        def urlopen(url: str, timeout: int):
            for suffix, year in published.items():
                if url.endswith(suffix):
                    return io.BytesIO(str(year).encode())
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)

        monkeypatch.setattr(cli.urllib.request, "urlopen", urlopen)
        monkeypatch.setattr(
            cli.acroform, "detect_form_year", lambda p: int(Path(p).read_bytes())
        )
        monkeypatch.setattr(cli.acroform, "load_widgets", lambda p: [])
        return published

    def test_this_years_copy_is_preferred_to_the_newest(self, irs, tmp_path: Path) -> None:
        irs |= {"irs-prior/f1040--2025.pdf": 2025, "irs-pdf/f1040.pdf": 2026}
        cli.fetch_form("f1040", tmp_path)
        assert (tmp_path / "f1040.pdf").read_bytes() == b"2025"

    def test_a_form_with_no_yearly_copy(self, irs, tmp_path: Path) -> None:
        irs |= {"irs-pdf/fw9.pdf": 2024}
        cli.fetch_form("fw9", tmp_path)
        assert (tmp_path / "fw9.pdf").exists()

    def test_the_wrong_year_does_not_replace_the_right_one(self, irs, tmp_path: Path) -> None:
        (tmp_path / "f1040.pdf").write_bytes(b"2025")
        irs |= {"irs-pdf/f1040.pdf": 2026}
        with pytest.raises(typer.Exit):
            cli.fetch_form("f1040", tmp_path)
        assert [p.name for p in tmp_path.iterdir()] == ["f1040.pdf"]
        assert (tmp_path / "f1040.pdf").read_bytes() == b"2025"


# ---------------------------------------------------------------------------
# Form handling — needs the real 1040
# ---------------------------------------------------------------------------


@requires_form
class TestFormMapping:
    def test_resolves_the_wage_line_to_the_right_widget(self) -> None:
        agent = FormMappingAgent(FixtureClient(), MemoryCache())
        catalog = agent.build_catalog(str(TEMPLATE))
        wages = catalog.by_key()["wages_w2_box1"]
        assert wages.line == "1a"
        assert wages.acro_name.endswith("f1_47[0]")

    def test_two_column_rows_do_not_bleed(self) -> None:
        """2a and 2b sit on one row; each must claim only its own label."""
        catalog = FormMappingAgent(FixtureClient(), MemoryCache()).build_catalog(
            str(TEMPLATE)
        )
        by_key = catalog.by_key()
        assert by_key["interest_tax_exempt"].line == "2a"
        assert by_key["interest_taxable"].line == "2b"
        assert by_key["interest_tax_exempt"].acro_name != (
            by_key["interest_taxable"].acro_name
        )

    def test_a_checkbox_is_labelled_by_the_text_after_it(self) -> None:
        """The box comes first and its label follows, unlike every money line.

        Reading leftwards from the Head of household box finds "Single", the
        label of the box before it, and for a while choosing Single ticked Head
        of household. Reading the written value back could not catch that: the
        write landed exactly where it was sent.
        """
        catalog = FormMappingAgent(FixtureClient(), MemoryCache()).build_catalog(
            str(TEMPLATE)
        )
        by_key = catalog.by_key()
        on_states = {w.acro_name: w.on_states for w in acroform.load_widgets(TEMPLATE)}

        for status, export_value in STATUS_EXPORT_VALUE.items():
            mapping = by_key[_STATUS_KEY[status]]
            assert on_states[mapping.acro_name] == (f"/{export_value}",), status

        # Line 6d mentions "married filing separately" in passing. It is not
        # the filing status box and must not be mistaken for it.
        separately = by_key["filing_status_married_separately"]
        assert not separately.acro_name.endswith("c1_42[0]")

    def test_no_two_1040_fields_claim_the_same_key(self) -> None:
        """by_key() keeps one field per key, so a duplicate silently loses a box."""
        catalog = FormMappingAgent(FixtureClient(), MemoryCache()).build_catalog(
            str(TEMPLATE)
        )
        keys = [m.semantic_key for m in catalog.mappings if m.resolved]
        assert sorted(keys) == sorted(set(keys))

    def test_second_run_is_served_from_cache(self) -> None:
        cache = MemoryCache()
        cold = FormMappingAgent(FixtureClient(), cache)
        cold.build_catalog(str(TEMPLATE))
        assert cold.stats.llm_calls > 0
        assert not cold.stats.cache_hit

        warm = FormMappingAgent(FixtureClient(), cache)
        warm.build_catalog(str(TEMPLATE))
        assert warm.stats.cache_hit
        assert warm.stats.llm_calls == 0

    def test_cache_is_keyed_on_the_form_digest(self) -> None:
        """A different form revision must not reuse last year's mapping."""
        cache = MemoryCache()
        FormMappingAgent(FixtureClient(), cache).build_catalog(str(TEMPLATE))
        assert cache.get("a-different-digest") is None


@requires_form
class TestEndToEnd:
    def _run(self, taxpayer: Taxpayer, tmp_path: Path):
        llm = FixtureClient()
        documents = [str(p) for p in write_sample_documents(tmp_path / "docs")]
        orchestrator = Orchestrator(
            extraction=ExtractionAgent(llm),
            mapping=FormMappingAgent(llm, MemoryCache()),
            validation=ValidationAgent(BM25Store()),
        )
        return orchestrator.file_return(
            taxpayer=taxpayer,
            document_paths=documents,
            template_pdf=TEMPLATE,
            output_pdf=tmp_path / "filled.pdf",
        )

    def test_every_intended_value_is_present_in_the_written_pdf(
        self, taxpayer: Taxpayer, tmp_path: Path
    ) -> None:
        result = self._run(taxpayer, tmp_path)
        stored = acroform.read_back(tmp_path / "filled.pdf")

        assert result.validation.ok
        assert result.fields_written == result.fields_attempted
        # Reading the file back is the only proof that a write landed.
        assert len(stored) == result.fields_written

    def test_key_lines_land_in_the_correct_boxes(
        self, taxpayer: Taxpayer, tmp_path: Path
    ) -> None:
        self._run(taxpayer, tmp_path)
        stored = {
            name.split(".")[-1]: value
            for name, value in acroform.read_back(tmp_path / "filled.pdf").items()
        }
        assert stored["f1_47[0]"] == "92,450"  # line 1a wages
        assert stored["f1_59[0]"] == "1,284"  # line 2b taxable interest
        assert stored["f2_06[0]"] == "77,984"  # line 15 taxable income
        assert stored["f1_16[0]"] == SAMPLE_SSN.replace("-", "")  # comb field

    @pytest.mark.parametrize("status", list(STATUS_EXPORT_VALUE))
    def test_the_chosen_filing_status_is_the_one_box_ticked(
        self, taxpayer: Taxpayer, tmp_path: Path, status: FilingStatus
    ) -> None:
        """Judged by the box's export value, never by the name we wrote to."""
        self._run(taxpayer.model_copy(update={"filing_status": status}), tmp_path)

        buttons = {
            w.acro_name for w in acroform.load_widgets(TEMPLATE) if w.field_type == "/Btn"
        }
        ticked = [
            value
            for name, value in acroform.read_back(tmp_path / "filled.pdf").items()
            if name in buttons
        ]
        # Exactly one checkbox on the whole return, and it is this status's.
        assert ticked == [STATUS_EXPORT_VALUE[status]]

    def test_a_refund_is_written_as_an_amount_not_a_tick(
        self, taxpayer: Taxpayer, tmp_path: Path
    ) -> None:
        """Line 35a has a Form 8888 checkbox printed inside its own sentence."""
        # Filing jointly on the same income lowers the tax below what was
        # withheld, so this return is owed money back.
        joint = taxpayer.model_copy(update={"filing_status": FilingStatus.MARRIED_JOINTLY})
        result = self._run(joint, tmp_path)
        refund = result.return_.value("refund_requested")
        assert refund > 0

        stored = {
            name.split(".")[-1]: value
            for name, value in acroform.read_back(tmp_path / "filled.pdf").items()
        }
        assert stored["f2_31[0]"] == f"{refund:,.0f}"  # the line 35a amount box
        assert "c2_15[0]" not in stored  # "Form 8888 is attached" stays clear

    def test_each_name_lands_in_its_own_persons_box(
        self, taxpayer: Taxpayer, tmp_path: Path
    ) -> None:
        """Both rows are captioned "Last name"; only position tells them apart."""
        joint = taxpayer.model_copy(
            update={
                "filing_status": FilingStatus.MARRIED_JOINTLY,
                "spouse_first_name": "Robin",
                "spouse_last_name": "Okafor",
            }
        )
        for person, expected_spouse in ((taxpayer, None), (joint, "Okafor")):
            self._run(person, tmp_path)
            stored = {
                name.split(".")[-1]: value
                for name, value in acroform.read_back(tmp_path / "filled.pdf").items()
            }
            assert stored["f1_15[0]"] == person.last_name
            assert stored.get("f1_18[0]") == expected_spouse

    def test_ssn_is_written_as_nine_bare_digits(
        self, taxpayer: Taxpayer, tmp_path: Path
    ) -> None:
        """The SSN boxes are comb fields with /MaxLen 9.

        pypdf writes an over-length value without complaint, so this went
        unnoticed until the browser port hit pdf-lib, which rejects it.
        """
        self._run(taxpayer, tmp_path)
        stored = {
            name.split(".")[-1]: value
            for name, value in acroform.read_back(tmp_path / "filled.pdf").items()
        }
        assert stored["f1_16[0]"] == SAMPLE_SSN.replace("-", "")
        assert len(stored["f1_16[0]"]) == 9

    def test_zero_lines_are_left_blank_not_written_as_zero(
        self, taxpayer: Taxpayer, tmp_path: Path
    ) -> None:
        self._run(taxpayer, tmp_path)
        stored = acroform.read_back(tmp_path / "filled.pdf")
        assert "0" not in stored.values()

    def test_an_invalid_return_is_refused(
        self, taxpayer: Taxpayer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import taxorchestra.agents.orchestrator as orchestrator_module

        def broken(taxpayer_arg, documents, **kwargs):
            result = compute_return(taxpayer_arg, documents, **kwargs)
            for line in result.lines:
                if line.semantic_key == "total_income":
                    line.value = Decimal("999999")
            return result

        monkeypatch.setattr(orchestrator_module, "compute_return", broken)
        with pytest.raises(ValueError, match="refusing to write an invalid return"):
            self._run(taxpayer, tmp_path)


@requires_form
class TestAcroForm:
    def test_the_form_has_no_usable_metadata(self) -> None:
        """The premise of the whole mapping pipeline, asserted."""
        from pypdf import PdfReader

        fields = PdfReader(str(TEMPLATE)).get_fields() or {}
        assert len(fields) > 200
        assert not any(meta.get("/TU") for meta in fields.values())

    def test_writing_an_unknown_field_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(KeyError, match="not present in the template"):
            acroform.fill(TEMPLATE, tmp_path / "x.pdf", {"no.such.field": "1"})


# ---------------------------------------------------------------------------
# Generalisation beyond the 1040
# ---------------------------------------------------------------------------

OTHER_FORMS = Path("data/forms")


def _form(name: str) -> Path:
    path = OTHER_FORMS / f"{name}.pdf"
    if not path.exists():
        pytest.skip(f"{name} not fetched — run `taxorchestra fetch-form --form {name}`")
    return path


class TestOtherForms:
    """The mapping pipeline is not 1040-specific, and this pins that down."""

    def test_schedule_b_is_a_table_and_resolves_by_column(self) -> None:
        """Schedule B has no per-row labels — every cell comes from phase 5."""
        agent = FormMappingAgent(FixtureClient(), MemoryCache())
        catalog = agent.build_catalog(str(_form("f1040sb")))

        labelled = [m for m in catalog.mappings if m.label_text]
        assert len(labelled) == len(catalog.mappings), "expected full label recovery"
        assert agent.stats.phase_counts[5] > 0, "no cells came from the table phase"

        cells = [m for m in catalog.mappings if m.row is not None]
        assert len(cells) > 20
        # Row indices make each cell separately addressable.
        assert "amount_row1" in catalog.by_key()

    def test_a_form_id_comes_from_the_file_not_a_constant(self) -> None:
        assert FormMappingAgent(FixtureClient(), MemoryCache()).build_catalog(
            str(_form("f1040sb"))
        ).form_id == "f1040sb"

    def test_values_round_trip_through_an_unfamiliar_form(self, tmp_path: Path) -> None:
        """Fill Schedule B, reopen it, and check each value landed.

        This is the generalisation claim in its strongest form: a form the
        pipeline was never tuned for, filled from semantic keys, verified by
        reading the written PDF back rather than by trusting the writer.
        """
        template = _form("f1040sb")
        catalog = FormMappingAgent(FixtureClient(), MemoryCache()).build_catalog(
            str(template)
        )

        values = {"amount_row1": 1284, "amount_row2": 512, "amount_row3": 96}
        rendered, unknown = render_values(catalog, values, str(template))
        assert unknown == []
        assert len(rendered) == len(values)

        out = tmp_path / "schedule-b.pdf"
        acroform.fill(template, out, rendered)

        stored = acroform.read_back(out)
        by_key = catalog.by_key()
        assert stored[by_key["amount_row1"].acro_name] == "1,284"
        assert stored[by_key["amount_row2"].acro_name] == "512"
        assert stored[by_key["amount_row3"].acro_name] == "96"

    def test_an_unknown_key_is_reported_not_silently_dropped(self) -> None:
        template = _form("f1040sb")
        catalog = FormMappingAgent(FixtureClient(), MemoryCache()).build_catalog(
            str(template)
        )
        rendered, unknown = render_values(
            catalog, {"not_a_field_on_this_form": 1}, str(template)
        )
        assert rendered == {}
        assert unknown == ["not_a_field_on_this_form"]

    @pytest.mark.parametrize(
        ("form", "floor"),
        [("f1040", 0.75), ("f1040sb", 0.95), ("f1040sc", 0.85), ("f1040sse", 0.95)],
    )
    def test_label_recovery_holds_across_the_form_family(
        self, form: str, floor: float
    ) -> None:
        catalog = FormMappingAgent(FixtureClient(), MemoryCache()).build_catalog(
            str(_form(form))
        )
        rate = sum(1 for m in catalog.mappings if m.label_text) / len(catalog.mappings)
        assert rate >= floor, f"{form} recovered {rate:.0%}, expected >= {floor:.0%}"

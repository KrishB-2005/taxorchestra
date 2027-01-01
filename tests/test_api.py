"""The HTTP layer: what it lets in, what it lets out, and what it survives.

Each test that prepares a return starts a real worker process, because the
isolation is the part worth testing.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader, PdfWriter

from taxorchestra import api
from taxorchestra.forms import acroform
from taxorchestra.llm.client import LLMError
from taxorchestra.models import Form1099NEC
from taxorchestra.samples import (
    SAMPLE_1099INT,
    SAMPLE_SSN,
    SAMPLE_W2,
    write_1099int_pdf,
    write_text_pdf,
    write_w2_pdf,
)

TEMPLATE = Path("data/forms/f1040.pdf")

pytestmark = pytest.mark.skipif(
    not TEMPLATE.exists(),
    reason="blank 1040 not present — run `taxorchestra fetch-form`",
)

PERSON = {
    "first_name": "Dana",
    "last_name": "Whitfield",
    "ssn": SAMPLE_SSN,
    "street": "418 Larkspur Lane",
    "city": "Silver Spring",
    "state": "MD",
    "zip_code": "20910",
}


SPOUSE = {
    "filing_status": "married_filing_jointly",
    "spouse_first_name": "Robin",
    "spouse_last_name": "Okafor",
    "spouse_ssn": "900-45-6789",
}


def make_client(**overrides: object) -> TestClient:
    settings = api.Settings(**{"requests_per_minute": 1000, **overrides})
    return TestClient(api.create_app(settings), raise_server_exceptions=False)


@pytest.fixture(scope="module")
def client():
    with make_client() as c:
        yield c


@pytest.fixture(scope="module")
def w2(tmp_path_factory) -> bytes:
    return write_w2_pdf(tmp_path_factory.mktemp("docs") / "w2.pdf", SAMPLE_W2).read_bytes()


@pytest.fixture(scope="module")
def int1099(tmp_path_factory) -> bytes:
    path = tmp_path_factory.mktemp("docs") / "int.pdf"
    return write_1099int_pdf(path, SAMPLE_1099INT).read_bytes()


def send(client: TestClient, *documents: bytes, headers: dict | None = None, **fields: str):
    return client.post(
        "/returns",
        data={**PERSON, **fields},
        files=[("documents", (f"{i}.pdf", d, "application/pdf")) for i, d in enumerate(documents)],
        headers=headers,
    )


def rewrite(source: bytes, **encrypt: str) -> bytes:
    writer = PdfWriter(clone_from=io.BytesIO(source))
    if encrypt:
        writer.encrypt(**encrypt)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def boxes(pdf: bytes, tmp_path: Path) -> dict[str, str]:
    path = tmp_path / "out.pdf"
    path.write_bytes(pdf)
    return {k.split(".")[-1]: v for k, v in acroform.read_back(path).items()}


class TestPreparingAReturn:
    def test_documents_in_filled_form_out(self, client, w2, int1099, tmp_path) -> None:
        response = send(client, w2, int1099)
        assert response.status_code == 200, response.text
        body = response.json()
        amounts = {line["key"]: line["amount"] for line in body["lines"]}
        assert amounts["total_income"] == "93734"
        assert amounts["amount_owed"] == "176"

        stored = boxes(base64.b64decode(body["pdf_base64"]), tmp_path)
        assert stored["f1_47[0]"] == "92,450"  # line 1a wages
        assert stored["f2_06[0]"] == "77,984"  # line 15 taxable income
        assert stored["f1_15[0]"] == "Whitfield"
        assert stored["f1_16[0]"] == SAMPLE_SSN.replace("-", "")

    def test_the_pdf_alone_when_asked_for(self, client, w2) -> None:
        response = send(client, w2, headers={"Accept": "application/pdf"})
        assert response.headers["content-type"] == "application/pdf"
        assert response.headers["cache-control"] == "no-store"
        assert len(PdfReader(io.BytesIO(response.content)).pages) == 2

    def test_a_joint_return_names_both_people(self, client, w2, tmp_path) -> None:
        response = send(client, w2, **SPOUSE)
        assert response.status_code == 200, response.text
        stored = boxes(base64.b64decode(response.json()["pdf_base64"]), tmp_path)
        assert (stored["f1_15[0]"], stored["f1_18[0]"]) == ("Whitfield", "Okafor")
        assert stored["f1_19[0]"] == "900456789"

    def test_a_two_earner_couple(self, client, w2, tmp_path) -> None:
        other = SAMPLE_W2.model_copy(
            update={"employee_ssn": "900-45-6789", "wages": Decimal("10000")}
        )
        spouse_w2 = write_w2_pdf(tmp_path / "s.pdf", other).read_bytes()
        response = send(client, w2, spouse_w2, **SPOUSE)
        assert response.status_code == 200, response.text
        amounts = {line["key"]: line["amount"] for line in response.json()["lines"]}
        assert amounts["wages_w2_box1"] == "102450"
        # Still nobody else's.
        assert send(client, spouse_w2).json()["error"] == "validation_failed"

    def test_every_line_the_totals_are_built_from_is_on_the_form(
        self, client, w2, tmp_path
    ) -> None:
        nec = Form1099NEC(
            payer_name="P", payer_tin="00-1", nonemployee_compensation=Decimal("20000")
        )
        document = write_text_pdf(
            tmp_path / "nec.pdf",
            [
                ("Form 1099-NEC Nonemployee Compensation", 12),
                (f"Payer: {nec.payer_name}", 12),
                (f"Payer TIN: {nec.payer_tin}", 12),
                (f"Box 1 - Nonemployee compensation: {nec.nonemployee_compensation}", 12),
            ],
        ).read_bytes()
        response = send(client, w2, document)
        stored = boxes(base64.b64decode(response.json()["pdf_base64"]), tmp_path)
        assert stored["f1_72[0]"] == "20,000"  # line 8
        assert stored["f1_73[0]"] == "112,450"  # line 9
        assert stored["f2_01[0]"] == stored["f1_75[0]"]  # 11b repeats 11a
        tax = stored["f2_08[0]"]  # line 16, then 18, 22 and 24
        assert [stored[f"f2_{n}[0]"] for n in ("10", "14", "16")] == [tax] * 3

    def test_two_at_once_do_not_mix(self, w2, tmp_path) -> None:
        names = ["Alder", "Birch"]
        with make_client(behind_cloud_run=True) as client, ThreadPoolExecutor(2) as pool:
            responses = [
                pool.submit(send, client, w2, last_name=n, headers={"X-Forwarded-For": ip})
                for n, ip in zip(names, ("10.0.0.1", "10.0.0.2"), strict=True)
            ]
        for name, response in zip(names, [r.result() for r in responses], strict=True):
            assert response.status_code == 200, response.text
            pdf = base64.b64decode(response.json()["pdf_base64"])
            assert boxes(pdf, tmp_path)["f1_15[0]"] == name


class TestWhatIsRefused:
    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("ssn", "123-45-6789"),  # could be a real person's
            ("ssn", "900-70-1234"),  # the ITIN range, also real people
            ("ssn", "٩٠٠١٢٣٤٥٦"),
            ("first_name", "x" * 41),
            ("first_name", "Дана"),
            ("last_name", "Whit\u202efield"),
            ("street", "1 Main\nSt"),
            ("state", "Maryland"),
            ("zip_code", "2091"),
            ("filing_status", "divorced"),
            ("spouse_first_name", "Robin"),  # filing single
        ],
    )
    def test_details_are_checked_without_being_repeated(self, client, w2, field, value) -> None:
        response = send(client, w2, **{field: value})
        assert response.status_code == 422
        assert response.json()["error"] == "invalid_request"
        assert response.json()["fields"]
        assert value not in json.dumps(response.json(), ensure_ascii=False)

    def test_a_missing_detail_is_named(self, client, w2) -> None:
        response = send(client, w2, city="")
        assert [f["field"] for f in response.json()["fields"]] == ["city"]

    def test_a_joint_return_with_no_spouse(self, client, w2) -> None:
        for missing in ({"spouse_ssn": ""}, {"spouse_first_name": "  "}):
            response = send(client, w2, **{**SPOUSE, **missing})
            assert response.json()["error"] == "invalid_request"

    def test_a_body_where_none_belongs(self, client) -> None:
        for path in ("/", "/health", "/returns/"):
            response = client.request("POST", path, content=b"x" * 100)
            assert response.json()["error"] == "unexpected_body"

    def test_not_a_pdf(self, client) -> None:
        response = send(client, b"<html>hello</html>")
        assert (response.status_code, response.json()["error"]) == (415, "not_a_pdf")

    def test_an_unreadable_pdf(self, client, w2) -> None:
        response = send(client, w2, b"%PDF-1.7\n" + b"\x00garbage" * 40)
        assert response.status_code == 422
        assert response.json()["error"] == "document_unreadable"
        assert response.json()["document"] == 2

    def test_a_password_protected_pdf(self, client, w2) -> None:
        locked = rewrite(w2, user_password="secret", algorithm="RC4-128")
        assert send(client, locked).json()["error"] == "document_encrypted"

    def test_too_many_pages(self, client) -> None:
        writer = PdfWriter()
        for _ in range(6):
            writer.add_blank_page(612, 792)
        out = io.BytesIO()
        writer.write(out)
        assert send(client, out.getvalue()).json()["error"] == "document_page_count"

    def test_some_other_document(self, client, tmp_path) -> None:
        letter = write_text_pdf(tmp_path / "x.pdf", [("Dear Dana,", 12)]).read_bytes()
        assert send(client, letter).json()["error"] == "document_unrecognised"

    def test_absurd_amounts(self, client, tmp_path) -> None:
        silly = SAMPLE_W2.model_copy(update={"wages": SAMPLE_W2.wages * 10**24})
        document = write_w2_pdf(tmp_path / "x.pdf", silly).read_bytes()
        assert send(client, document).json()["error"] == "amount_out_of_range"

    def test_too_many_documents(self, client, w2) -> None:
        assert send(client, *[w2] * 6).json()["error"] == "too_many_files"

    def test_a_document_over_the_limit(self, client, w2) -> None:
        response = send(client, w2 + b"\n" * api.MAX_FILE_BYTES)
        assert (response.status_code, response.json()["error"]) == (413, "file_too_large")

    def test_a_body_over_the_limit_with_no_declared_length(self, client) -> None:
        sent = 0

        def endless():
            nonlocal sent
            while sent < 40 * 1024 * 1024:
                sent += 65536
                yield b"x" * 65536

        response = client.post(
            "/returns",
            content=endless(),
            headers={"Content-Type": "multipart/form-data; boundary=b"},
        )
        assert (response.status_code, response.json()["error"]) == (413, "body_too_large")


class TestSurviving:
    def test_a_job_that_overstays_is_killed_and_the_next_one_works(self, w2) -> None:
        with make_client(job_timeout_seconds=0.05, max_concurrent_jobs=1) as client:
            response = send(client, w2)
            assert (response.status_code, response.json()["error"]) == (
                422,
                "document_too_complex",
            )
            runner = client.app.state.runner
            object.__setattr__(runner.settings, "job_timeout_seconds", 30.0)
            assert send(client, w2).status_code == 200

    def test_a_decompression_bomb(self, client) -> None:
        """Half a megabyte on the wire, half a gigabyte once inflated."""
        bomb = zlib.compress(b"(A) Tj " * (500_000_000 // 7), 9)
        pdf = (
            b"%%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
            b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
            b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 9 9]/Contents 4 0 R>>endobj\n"
            b"4 0 obj<</Filter/FlateDecode/Length %d>>stream\n" % len(bomb)
            + bomb
            + b"\nendstream endobj\ntrailer<</Root 1 0 R>>\n%%EOF"
        )
        assert len(pdf) < api.MAX_FILE_BYTES
        response = send(client, pdf)
        assert response.status_code == 422
        assert response.json()["error"].startswith("document_")

    def test_rate_limit(self, w2) -> None:
        with make_client(requests_per_minute=2) as client:
            codes = [send(client, b"no").status_code for _ in range(3)]
            assert codes == [415, 415, 429]
            assert client.get("/health").status_code == 200

    def test_malformed_uploads_count_too(self) -> None:
        """Parsing them is the expensive part, so it has to happen after counting."""
        with make_client(requests_per_minute=2) as client:
            codes = [client.post("/returns", data={"x": "y"}).status_code for _ in range(3)]
        assert codes == [422, 422, 429]

    def test_one_connections_ipv6_addresses_count_as_one(self) -> None:
        with make_client(requests_per_minute=1, behind_cloud_run=True) as client:
            codes = [
                send(client, b"no", headers={"X-Forwarded-For": address}).status_code
                for address in ("2001:db8:1:2::1", "2001:db8:1:2:ffff::9", "2001:db8:1:3::1")
            ]
        assert codes == [415, 429, 415]

    def test_a_slow_visitor_leaves_a_slot_for_the_next(self, w2, monkeypatch) -> None:
        with make_client(behind_cloud_run=True) as client:
            runner = client.app.state.runner
            monkeypatch.setattr(runner, "WAIT_SECONDS", 0.5)
            real = runner._spawn
            slow_person = {"X-Forwarded-For": "10.0.0.1"}

            def spawn(job: dict) -> dict:
                if job["taxpayer"]["last_name"] == "Slow":
                    time.sleep(4)
                return real(job)

            monkeypatch.setattr(runner, "_spawn", spawn)
            with ThreadPoolExecutor(2) as pool:
                slow = [
                    pool.submit(send, client, w2, headers=slow_person, last_name="Slow")
                    for _ in range(2)
                ]
                time.sleep(1)
                other = send(client, w2, headers={"X-Forwarded-For": "10.0.0.2"})
            assert other.status_code == 200
            assert sorted(f.result().status_code for f in slow) == [200, 503]
            assert send(client, w2, headers=slow_person).status_code == 200

    def test_leaving_mid_upload_is_not_a_crash(self, client) -> None:
        async def receive() -> dict:
            return {"type": "http.disconnect"}

        async def send_(_: dict) -> None: ...

        scope = {
            "type": "http", "method": "POST", "path": "/returns", "raw_path": b"/returns",
            "query_string": b"", "headers": [(b"content-length", b"1000")], "root_path": "",
            "scheme": "http", "server": ("x", 80), "client": ("10.0.0.1", 1), "http_version": "1.1",
        }  # fmt: skip
        asyncio.run(client.app(scope, receive, send_))

    def test_a_misspelled_provider_stops_the_server_starting(self) -> None:
        with pytest.raises(LLMError, match="gemeni"), make_client(extraction_provider="gemeni"):
            pass

    def test_a_forged_forwarded_address_does_not_dodge_the_limit(self) -> None:
        with make_client(requests_per_minute=1, behind_cloud_run=True) as client:
            codes = [
                send(client, b"no", headers={"X-Forwarded-For": f"10.0.0.{i}, 203.0.113.9"})
                .status_code
                for i in range(2)
            ]
        assert codes == [415, 429]

    def test_the_wrong_years_form_stops_the_server_starting(self, monkeypatch) -> None:
        monkeypatch.setattr(api.taxdata, "TAX_YEAR", 2031)
        with pytest.raises(RuntimeError, match="tax tables are for 2031"), make_client():
            pass


class TestPrivacy:
    def test_an_ssn_mismatch_is_reported_without_either_ssn(
        self, client, w2, caplog, capfd
    ) -> None:
        caplog.set_level(logging.DEBUG)
        response = send(client, w2, ssn="900-11-2222")
        assert response.json()["error"] == "validation_failed"
        assert response.json()["issues"][0]["field"] == "taxpayer_ssn"
        captured = capfd.readouterr()
        everywhere = response.text + caplog.text + captured.out + captured.err
        for secret in (SAMPLE_SSN, "900-11-2222", "900112222", "900123456", "Whitfield"):
            assert secret not in everywhere

    def test_a_bug_does_not_leak_its_message(self, client, w2, monkeypatch, caplog) -> None:
        def broken(*_: object) -> None:
            raise OSError(f"could not open /srv/{SAMPLE_SSN}.pdf")

        monkeypatch.setattr(client.app.state.runner, "_spawn", broken)
        caplog.set_level(logging.DEBUG)
        response = send(client, w2)
        assert (response.status_code, response.json()["error"]) == (500, "internal")
        assert SAMPLE_SSN not in response.text + caplog.text
        assert '"error_class": "OSError"' in caplog.text

    def test_nothing_is_left_on_disk(self, client, w2, monkeypatch, tmp_path) -> None:
        monkeypatch.setattr(api.tempfile, "tempdir", str(tmp_path))
        assert send(client, w2).status_code == 200
        assert send(client, b"%PDF-broken").status_code == 422
        assert list(tmp_path.iterdir()) == []


class TestModelBudget:
    def test_unused_calls_are_given_back(self, w2) -> None:
        with make_client(extraction_provider="fixture", model_calls_per_day=1) as client:
            # The sample is readable for free, so the one call is never spent.
            assert [send(client, w2).status_code for _ in range(2)] == [200, 200]
            assert client.app.state.runner.budget.used == 0

    def test_a_spent_budget_falls_back_to_the_free_reader(self, w2, monkeypatch) -> None:
        with make_client(extraction_provider="fixture", model_calls_per_day=0) as client:
            jobs = []
            real = client.app.state.runner._spawn
            monkeypatch.setattr(
                client.app.state.runner, "_spawn", lambda job: jobs.append(job) or real(job)
            )
            assert send(client, w2).status_code == 200
            assert jobs[0]["extraction_provider"] is None

    def test_a_call_that_was_made_is_spent(self, tmp_path, monkeypatch) -> None:
        scan = write_text_pdf(tmp_path / "scan.pdf", [("", 12)]).read_bytes()
        with make_client(extraction_provider="fixture", model_calls_per_day=1) as client:
            runner = client.app.state.runner
            providers = []
            real = runner._spawn
            monkeypatch.setattr(
                runner,
                "_spawn",
                lambda job: providers.append(job["extraction_provider"]) or real(job),
            )
            for _ in range(2):
                response = send(client, scan)
                assert response.json()["error"] == "document_unrecognised"
                assert "model_calls" not in response.json()
                assert runner.budget.used == 1
            assert providers == ["fixture", None]


class TestPage:
    def test_the_page_and_everything_it_loads(self, client) -> None:
        page = client.get("/")
        assert page.status_code == 200
        assert "Made-up documents only" in page.text
        assert "script-src 'self'" in page.headers["content-security-policy"]
        for path in ("/static/app.js", "/static/style.css", "/docs", "/openapi.json"):
            assert client.get(path).status_code == 200, path

    def test_the_samples_offered_can_be_filed(self, client) -> None:
        names = ("w2-northwind.pdf", "1099int-cedar-ridge.pdf")
        documents = [client.get(f"/samples/{n}").content for n in names]
        assert send(client, *documents).status_code == 200
        assert client.get("/samples/..%2fapi.py").status_code == 404

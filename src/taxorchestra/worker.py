"""One return, in one disposable process.

The web API runs this module as a child process per request and kills it if it
overstays. That is the only reliable way to put a limit on a PDF from a
stranger: a small crafted file can send the parser into a loop or inflate to
gigabytes without ever raising, a thread cannot be killed, and a regex that is
backtracking holds the GIL so nothing else in its process runs either.

Protocol: a JSON job on stdin, a JSON outcome on stdout, the filled form at
`output_path`. Failures come back as a fixed `code`, never as exception text,
because the pipeline's own messages quote SSNs and file paths.
"""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from typing import Any

MAX_PAGES_PER_DOCUMENT = 5
MAX_AMOUNT = Decimal("99999999.99")
MEMORY_LIMIT_BYTES = 768 * 1024 * 1024
OUTPUT_LIMIT_BYTES = 20 * 1024 * 1024


class JobError(Exception):
    """A failure the caller may be told about, by code."""

    def __init__(self, code: str, **detail: Any) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail


def _limit_resources(cpu_seconds: int) -> None:
    """Hard ceilings from the kernel. Linux only; elsewhere the timeout stands alone."""
    try:
        import resource
    except ModuleNotFoundError:
        return
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_LIMIT_BYTES, OUTPUT_LIMIT_BYTES))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _read_document(index: int, path: str, extraction: Any) -> Any:
    from pypdf import PdfReader

    from taxorchestra.llm.client import LLMUnavailable

    try:
        reader = PdfReader(path)
        encrypted = reader.is_encrypted
        pages = 0 if encrypted else len(reader.pages)
    except Exception:
        raise JobError("document_unreadable", document=index) from None
    if encrypted:
        raise JobError("document_encrypted", document=index)
    if not 1 <= pages <= MAX_PAGES_PER_DOCUMENT:
        raise JobError("document_page_count", document=index)

    try:
        record = extraction.extract(path).document
    except ValueError as exc:
        if isinstance(exc.__cause__, LLMUnavailable):
            # Our fault, not the document's, and the operator needs to see it.
            raise JobError(
                "reader_unavailable", document=index, error_class=exc.__cause__.reason
            ) from None
        # Not a W-2 or 1099 we can read, or the model could not read it either.
        raise JobError("document_unrecognised", document=index) from None
    except Exception:
        raise JobError("document_unreadable", document=index) from None

    for value in record.model_dump().values():
        if isinstance(value, Decimal) and not 0 <= value <= MAX_AMOUNT:
            raise JobError("amount_out_of_range", document=index)
    return record


class _CountingClient:
    """Counts model calls, so the API can hold a daily budget."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.name = inner.name
        self.calls = 0

    def parse(self, **kwargs: Any) -> Any:
        self.calls += 1
        return self.inner.parse(**kwargs)


def run(job: dict[str, Any]) -> dict[str, Any]:
    from taxorchestra.agents.extraction import ExtractionAgent
    from taxorchestra.agents.mapping import FormMappingAgent
    from taxorchestra.agents.orchestrator import Orchestrator
    from taxorchestra.agents.validation import ValidationAgent
    from taxorchestra.cache.store import build_cache
    from taxorchestra.knowledge.store import BM25Store
    from taxorchestra.llm.client import FixtureClient, build_client
    from taxorchestra.models import Taxpayer
    from taxorchestra.returns import compute_return

    provider = job.get("extraction_provider")
    reader_llm = _CountingClient(build_client(provider)) if provider else None
    calls = (lambda: reader_llm.calls) if reader_llm else (lambda: 0)

    try:
        extraction = ExtractionAgent(reader_llm)
        documents = [
            _read_document(i, path, extraction)
            for i, path in enumerate(job["document_paths"], start=1)
        ]

        taxpayer = Taxpayer.model_validate(job["taxpayer"])
        validation = ValidationAgent(BM25Store())
        # file_documents() runs this same check, but reports a failure as one
        # string with the SSNs in it. Ask first, and keep the structure.
        report = validation.validate(compute_return(taxpayer, documents), documents)
        if not report.ok:
            raise JobError(
                "validation_failed",
                issues=[
                    {"field": i.semantic_key, "citation": i.citation} for i in report.errors
                ],
            )

        result = Orchestrator(
            extraction=extraction,
            # Naming the form's fields is settled by rules and cached. A model
            # adds nothing there but ~170 calls on every cold start.
            mapping=FormMappingAgent(FixtureClient(), build_cache()),
            validation=validation,
        ).file_documents(
            taxpayer=taxpayer,
            documents=documents,
            template_pdf=job["template_path"],
            output_pdf=job["output_path"],
        )
    except JobError as exc:
        return {"ok": False, "code": exc.code, "model_calls": calls(), **exc.detail}

    return {
        "ok": True,
        "model_calls": calls(),
        "tax_year": result.tax_year,
        "fields_written": result.fields_written,
        "documents": [d.kind.value for d in documents],
        "lines": [
            {
                "line": line.line,
                "key": line.semantic_key,
                "amount": str(line.value),
                "derivation": line.derivation,
            }
            for line in result.return_.lines
        ],
        "warnings": [
            {"field": i.semantic_key, "message": i.message, "citation": i.citation}
            for i in result.validation.issues
        ],
    }


def main() -> int:
    job = json.loads(sys.stdin.buffer.read())
    _limit_resources(int(job["cpu_seconds"]))
    # The pipeline must not be able to write into the reply.
    reply, sys.stdout = sys.stdout, sys.stderr
    try:
        outcome = run(job)
    except (MemoryError, RecursionError):
        outcome = {"ok": False, "code": "document_too_complex"}
    except Exception as exc:
        # The class name is enough to find a bug by and carries no user data.
        outcome = {
            "ok": False,
            "code": "internal",
            "error_class": type(exc).__name__,
        }
    reply.write(json.dumps(outcome))
    reply.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

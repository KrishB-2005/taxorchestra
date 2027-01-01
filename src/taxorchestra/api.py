"""HTTP front end: upload W-2s and 1099s, get a filled Form 1040 back.

    uvicorn taxorchestra.api:app

Written to be put on the public internet as a demonstration, which shapes most
of what is here. The pipeline itself is untouched; this module's job is to
decide what is allowed to reach it and what is allowed to come back out.

  - Every return is prepared in a child process that is killed if it overstays
    (see `worker`). Nothing from a stranger is parsed in the server process.
  - The body is counted as it arrives and refused past a limit, before any of it
    is parsed.
  - Only SSNs from the range the SSA never issues are accepted, and the pipeline
    already requires a W-2 to carry the same SSN as the return, so a real W-2
    cannot be filed here by mistake.
  - Nothing is kept. Uploads live in a temporary directory for the length of one
    request, and logs record sizes, timings and outcome codes only.
"""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic import model_validator as pydantic_model_validator
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from taxorchestra import __version__, taxdata
from taxorchestra.forms import acroform
from taxorchestra.llm.client import build_client
from taxorchestra.models import FilingStatus
from taxorchestra.samples import write_sample_documents

log = logging.getLogger("taxorchestra.api")

STATIC_DIR = Path(__file__).parent / "static"

MAX_BODY_BYTES = 3 * 1024 * 1024
MAX_FILE_BYTES = 1024 * 1024
MAX_FILES = 5
BODY_TIMEOUT_SECONDS = 20.0

# What the caller is told for each outcome. The code is the contract; the
# sentence is for people. Anything not listed here is a bug and becomes a 500.
ERRORS: dict[str, tuple[int, str]] = {
    "body_too_large": (413, "The upload is too large. The limit is 3 MB in total."),
    "body_timeout": (408, "The upload took too long to arrive."),
    "unexpected_body": (400, "That address does not take an upload."),
    "file_too_large": (413, "That document is too large. The limit is 1 MB each."),
    "too_many_files": (422, f"Send between 1 and {MAX_FILES} documents."),
    "not_a_pdf": (415, "That document is not a PDF."),
    "invalid_request": (422, "Some of the details need fixing."),
    "document_unreadable": (422, "That PDF could not be read."),
    "document_encrypted": (422, "That PDF is password protected."),
    "document_page_count": (422, "That PDF has too many pages. The limit is 5."),
    "document_unrecognised": (
        422,
        "That PDF was not recognised as a single W-2, 1099-INT, 1099-DIV or 1099-NEC. "
        "Put each document in its own PDF.",
    ),
    "reader_unavailable": (
        503,
        "That PDF has no readable text, and the service that reads scans is not available.",
    ),
    "document_too_complex": (422, "Those documents took too long or too much memory to read."),
    "amount_out_of_range": (422, "That document has an amount outside the supported range."),
    "validation_failed": (422, "The return did not pass its checks, so it was not written."),
    "rate_limited": (429, "Too many requests. Try again in a minute."),
    "busy": (503, "The demo is busy. Try again in a few seconds."),
    "internal": (500, "Something went wrong on our side."),
}


class ApiError(Exception):
    def __init__(self, code: str, **detail: Any) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail


def _error_response(code: str, **detail: Any) -> JSONResponse:
    status, message = ERRORS[code]
    headers = {"Retry-After": "10"} if status in (429, 503) else None
    return JSONResponse({"error": code, "message": message, **detail}, status, headers)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    template: Path = Path("data/forms/f1040.pdf")
    # None means the free text-layer reader only. "gemini" adds a paid fallback
    # for documents it cannot read.
    extraction_provider: str | None = None
    model_calls_per_day: int = 50
    job_timeout_seconds: float = 20.0
    max_concurrent_jobs: int = 2
    requests_per_minute: int = 10
    # Cloud Run appends the address it saw to X-Forwarded-For. Everywhere else
    # that header is whatever the client typed, so it is only read there.
    behind_cloud_run: bool = False

    @classmethod
    def from_env(cls) -> Settings:
        provider = os.getenv("TAXORCHESTRA_API_EXTRACTION_PROVIDER", "").strip().lower() or None
        return cls(
            template=Path(os.getenv("TAXORCHESTRA_TEMPLATE", str(cls.template))),
            extraction_provider=provider,
            model_calls_per_day=int(
                os.getenv("TAXORCHESTRA_API_MODEL_CALLS_PER_DAY", cls.model_calls_per_day)
            ),
            job_timeout_seconds=float(
                os.getenv("TAXORCHESTRA_API_JOB_TIMEOUT", 60.0 if provider else 20.0)
            ),
            max_concurrent_jobs=int(
                os.getenv("TAXORCHESTRA_API_MAX_JOBS", cls.max_concurrent_jobs)
            ),
            requests_per_minute=int(
                os.getenv("TAXORCHESTRA_API_REQUESTS_PER_MINUTE", cls.requests_per_minute)
            ),
            behind_cloud_run="K_SERVICE" in os.environ,
        )


# ---------------------------------------------------------------------------
# What a caller may send
# ---------------------------------------------------------------------------


def _printable(value: str) -> str:
    """Characters the form's own fonts can draw, and nothing invisible.

    The 1040's fields use Latin-1 fonts. A name in another script is stored
    correctly but drawn as the wrong letters, which is worse than being told.
    """
    for ch in value:
        if ord(ch) > 0xFF or unicodedata.category(ch)[0] == "C":
            raise ValueError("use Latin letters, digits and punctuation only")
    return value


class TaxpayerInput(BaseModel):
    """Tighter than `models.Taxpayer`, which trusts whoever is at the keyboard."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    first_name: str = Field(min_length=1, max_length=40)
    last_name: str = Field(min_length=1, max_length=40)
    ssn: str
    street: str = Field(min_length=1, max_length=60)
    apartment: str | None = Field(default=None, max_length=10)
    city: str = Field(min_length=1, max_length=40)
    state: str = Field(pattern=r"^[A-Z]{2}$")
    zip_code: str = Field(pattern=r"^[0-9]{5}(-[0-9]{4})?$")
    filing_status: FilingStatus
    spouse_first_name: str | None = Field(default=None, max_length=40)
    spouse_last_name: str | None = Field(default=None, max_length=40)
    spouse_ssn: str | None = None

    @field_validator(
        "first_name", "last_name", "street", "apartment", "city",
        "spouse_first_name", "spouse_last_name",
    )
    @classmethod
    def _drawable(cls, v: str | None) -> str | None:
        return _printable(v) if v is not None else None

    @field_validator("ssn", "spouse_ssn")
    @classmethod
    def _synthetic_only(cls, v: str | None) -> str | None:
        if v is None:
            return None
        digits = v.replace("-", "")
        # 9xx is never issued as an SSN. ITINs also start with 9, but with a
        # middle pair of 50 or more, and those do belong to people.
        made_up = (
            len(digits) == 9
            and digits.isascii()
            and digits.isdigit()
            and digits[0] == "9"
            and digits[3:5] < "50"
        )
        if not made_up:
            raise ValueError(
                "this demo only takes made-up SSNs: 9XX-XX-XXXX with a middle pair below 50"
            )
        return digits

    @pydantic_model_validator(mode="after")
    def _spouse_exactly_when_joint(self) -> TaxpayerInput:
        spouse = (self.spouse_first_name, self.spouse_last_name, self.spouse_ssn)
        joint = self.filing_status is FilingStatus.MARRIED_JOINTLY
        if joint and not all(spouse):
            raise ValueError("a joint return needs the spouse's first name, last name and SSN")
        if any(spouse) and not joint:
            raise ValueError("spouse details are only used when filing jointly")
        return self

    def as_pipeline_input(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        address = {k: data.pop(k) for k in ("street", "apartment", "city", "state", "zip_code")}
        return {**data, "address": address}


def _safe_field_errors(errors: list[Any]) -> list[dict[str, str]]:
    """Where and what, without the `input` Pydantic attaches: it may be an SSN."""
    return [
        {
            "field": ".".join(str(p) for p in e["loc"] if p != "body") or "request",
            "message": e["msg"].removeprefix("Value error, "),
        }
        for e in errors
    ]


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------


def _takes_upload(scope: Scope) -> bool:
    return scope["method"] == "POST" and scope["path"] == "/returns"


def _client_key(scope: Scope, behind_cloud_run: bool) -> str:
    """Who a request counts against."""
    address = scope["client"][0] if scope.get("client") else "unknown"
    if behind_cloud_run:
        forwarded = [v for k, v in scope["headers"] if k == b"x-forwarded-for"]
        if forwarded:
            # Only the last entry is Google's. Any before it came with the request.
            address = forwarded[-1].decode("latin-1").split(",")[-1].strip()
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return address
    if ip.version == 4:
        return str(ip)
    if ip.ipv4_mapped:
        return str(ip.ipv4_mapped)
    # One connection gets a /64, so counting single addresses counts nothing.
    return str(ipaddress.ip_network((ip, 64), strict=False))


class RateLimitMiddleware:
    """Count an upload before reading it.

    Inside the endpoint would be too late: the form is parsed on the event loop
    before the endpoint is called, and a request it rejects never gets there, so
    malformed uploads would be unlimited.
    """

    def __init__(self, app: ASGIApp, limiter: RateLimiter, behind_cloud_run: bool) -> None:
        self.app = app
        self.limiter = limiter
        self.behind_cloud_run = behind_cloud_run

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and _takes_upload(scope):
            key = _client_key(scope, self.behind_cloud_run)
            if not self.limiter.allow(key):
                log.info(json.dumps({"event": "return", "outcome": "rate_limited"}))
                await _error_response("rate_limited")(scope, receive, send)
                return
        await self.app(scope, receive, send)


class BodyLimitMiddleware:
    """Hold the whole body, or refuse it, before the application sees any.

    FastAPI parses a multipart body to disk before the handler runs, and wraps
    whatever goes wrong there in a 400, so the limit has to sit outside it.
    Content-Length is checked only as a shortcut: a chunked request has none.
    """

    def __init__(self, app: ASGIApp, limit: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.limit = limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope["headers"])
        declared = headers.get(b"content-length", b"0")
        if not _takes_upload(scope):
            if declared.strip() not in (b"", b"0") or b"transfer-encoding" in headers:
                await _error_response("unexpected_body")(scope, receive, send)
            else:
                await self.app(scope, receive, send)
            return
        if declared.isdigit() and int(declared) > self.limit:
            await _error_response("body_too_large")(scope, receive, send)
            return

        chunks: list[bytes] = []
        size = 0
        try:
            async with asyncio.timeout(BODY_TIMEOUT_SECONDS):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        # Nobody is listening, but the middleware outside this
                        # one logs a crash if no response is ever started.
                        await Response(status_code=400)(scope, receive, send)
                        return
                    chunks.append(message.get("body", b""))
                    size += len(chunks[-1])
                    if size > self.limit:
                        await _error_response("body_too_large")(scope, receive, send)
                        return
                    if not message.get("more_body", False):
                        break
        except TimeoutError:
            await _error_response("body_timeout")(scope, receive, send)
            return

        pending: Message | None = {
            "type": "http.request",
            "body": b"".join(chunks),
            "more_body": False,
        }

        async def replay() -> Message:
            nonlocal pending
            if pending is not None:
                message, pending = pending, None
                return message
            return await receive()

        await self.app(scope, replay, send)


class RateLimiter:
    """Sliding one-minute window per address, in memory.

    Best effort by design: each instance counts for itself and forgets when it
    stops. The ceiling on cost is Cloud Run's instance limit, not this.
    """

    MAX_TRACKED = 10_000

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._seen: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, address: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = self._seen.setdefault(address, deque())
            self._seen.move_to_end(address)
            while hits and hits[0] <= now - 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return False
            hits.append(now)
            while len(self._seen) > self.MAX_TRACKED:
                self._seen.popitem(last=False)
            return True


class OnePerClient:
    """Lets each client have one return in progress at a time.

    There are only a couple of job slots. A file built to be slow holds one until
    the timeout, and without this a single visitor could keep them all.
    """

    def __init__(self) -> None:
        self._busy: set[str] = set()
        self._changed = threading.Condition()

    def acquire(self, key: str, timeout: float) -> bool:
        with self._changed:
            if not self._changed.wait_for(lambda: key not in self._busy, timeout):
                return False
            self._busy.add(key)
            return True

    def release(self, key: str) -> None:
        with self._changed:
            self._busy.discard(key)
            self._changed.notify_all()


@dataclass
class ModelBudget:
    """At most `per_day` paid model calls per UTC day, per instance."""

    per_day: int
    used: int = 0
    day: date | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def reserve(self, calls: int) -> bool:
        today = datetime.now(UTC).date()
        with self._lock:
            if self.day != today:
                self.day, self.used = today, 0
            if self.used + calls > self.per_day:
                return False
            self.used += calls
            return True

    def refund(self, calls: int) -> None:
        with self._lock:
            self.used = max(0, self.used - calls)


# ---------------------------------------------------------------------------
# Running a job
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Prepared:
    outcome: dict[str, Any]
    pdf: bytes


class JobRunner:
    WAIT_SECONDS = 5.0

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.slots = threading.BoundedSemaphore(settings.max_concurrent_jobs)
        self.clients = OnePerClient()
        self.budget = ModelBudget(settings.model_calls_per_day)

    def run(self, client: str, taxpayer: TaxpayerInput, documents: list[bytes]) -> Prepared:
        deadline = time.monotonic() + self.WAIT_SECONDS
        if not self.clients.acquire(client, self.WAIT_SECONDS):
            raise ApiError("busy")
        try:
            if not self.slots.acquire(timeout=max(0.0, deadline - time.monotonic())):
                raise ApiError("busy")
            try:
                return self._run(taxpayer, documents)
            finally:
                self.slots.release()
        finally:
            self.clients.release(client)

    def _run(self, taxpayer: TaxpayerInput, documents: list[bytes]) -> Prepared:
        # A document costs at most one model call, so reserve one each and give
        # back what the free reader made unnecessary. With the day's budget gone
        # the demo still works, on the free reader alone.
        provider = self.settings.extraction_provider
        reserved = len(documents) if provider else 0
        if reserved and not self.budget.reserve(reserved):
            provider, reserved = None, 0

        with tempfile.TemporaryDirectory(prefix="taxorchestra-") as tmp:
            paths = []
            for index, content in enumerate(documents, start=1):
                path = Path(tmp) / f"document-{index}.pdf"
                path.write_bytes(content)
                paths.append(str(path))
            output = Path(tmp) / "f1040-filled.pdf"

            outcome = self._spawn(
                {
                    "taxpayer": taxpayer.as_pipeline_input(),
                    "document_paths": paths,
                    "template_path": str(self.settings.template.resolve()),
                    "output_path": str(output),
                    "extraction_provider": provider,
                    "cpu_seconds": max(1, int(self.settings.job_timeout_seconds)),
                }
            )
            if reserved and outcome.get("model_calls") is not None:
                self.budget.refund(reserved - outcome["model_calls"])
            if not outcome.pop("ok"):
                code = outcome.pop("code")
                raise ApiError(code, **outcome)
            return Prepared(outcome=outcome, pdf=output.read_bytes())

    def _spawn(self, job: dict[str, Any]) -> dict[str, Any]:
        try:
            # The job goes over stdin: arguments are visible to every process on
            # the machine. stderr is dropped because a traceback would put
            # document text in the logs.
            done = subprocess.run(
                [sys.executable, "-m", "taxorchestra.worker"],
                input=json.dumps(job).encode(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=self.settings.job_timeout_seconds,
                check=False,
            )
            return json.loads(done.stdout)
        except subprocess.TimeoutExpired:
            return {"ok": False, "code": "document_too_complex"}
        except ValueError:
            # No reply at all: the kernel stopped it at a memory or CPU limit.
            return {"ok": False, "code": "document_too_complex"}


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

Documents = Annotated[
    list[UploadFile], File(description="W-2, 1099-INT, 1099-DIV or 1099-NEC PDFs.")
]
Text = Annotated[str, Form()]
OptionalText = Annotated[str | None, Form()]


def _check_template(template: Path) -> None:
    """Refuse to start on the wrong form rather than fill it in wrongly.

    The IRS reuses f1040.pdf for each year's form, so a fresh download can be a
    year ahead of the tax tables this code carries.
    """
    if not template.exists():
        raise RuntimeError(f"no blank form at {template}; run `taxorchestra fetch-form`")
    year = acroform.detect_form_year(template)
    if year != taxdata.TAX_YEAR:
        raise RuntimeError(
            f"{template} is the {year} form, but the tax tables are for {taxdata.TAX_YEAR}"
        )


# Parts of a failure that are for the log and not for the caller.
LOG_ONLY = ("error_class", "model_calls")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    runner = JobRunner(settings)
    limiter = RateLimiter(settings.requests_per_minute)
    samples: dict[str, bytes] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        _check_template(settings.template)
        if settings.extraction_provider:
            # A misspelled provider or a missing project would otherwise fail
            # every return, including those that never need a model.
            build_client(settings.extraction_provider)
        with tempfile.TemporaryDirectory() as tmp:
            for path in write_sample_documents(tmp):
                samples[path.name] = path.read_bytes()
        yield

    app = FastAPI(
        title="TaxOrchestra",
        version=__version__,
        description=(
            "Reads W-2s and 1099s and fills a real IRS Form 1040. A demonstration: "
            "use made-up documents only, and do not file the result."
        ),
        lifespan=lifespan,
        redoc_url=None,
    )
    app.state.runner = runner
    # Last added is outermost: headers, then the rate limit, then the body limit.
    app.add_middleware(BodyLimitMiddleware)
    app.add_middleware(
        RateLimitMiddleware, limiter=limiter, behind_cloud_run=settings.behind_cloud_run
    )

    @app.middleware("http")
    async def _headers(request: Request, call_next: Any) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers.setdefault("Cache-Control", "no-store")
        # /docs loads its interface from a CDN, so the strict policy is for the
        # page that handles documents.
        if request.url.path == "/":
            response.headers["Content-Security-Policy"] = (
                "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                "img-src 'self' data:; base-uri 'none'; form-action 'none'; "
                "frame-ancestors 'none'"
            )
        return response

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        detail = {k: v for k, v in exc.detail.items() if k not in LOG_ONLY}
        return _error_response(exc.code, **detail)

    @app.exception_handler(RequestValidationError)
    async def _bad_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _error_response("invalid_request", fields=_safe_field_errors(exc.errors()))

    def _prepare(request: Request, documents: list[UploadFile], **fields: Any) -> Prepared:
        started = time.perf_counter()
        entry: dict[str, Any] = {
            "event": "return",
            "request_id": uuid.uuid4().hex[:12],
            "files": len(documents),
            "bytes": sum(d.size or 0 for d in documents),
        }
        try:
            if not 1 <= len(documents) <= MAX_FILES:
                raise ApiError("too_many_files")
            contents = []
            for index, document in enumerate(documents, start=1):
                content = document.file.read(MAX_FILE_BYTES + 1)
                if len(content) > MAX_FILE_BYTES:
                    raise ApiError("file_too_large", document=index)
                if not content.startswith(b"%PDF-"):
                    raise ApiError("not_a_pdf", document=index)
                contents.append(content)
            try:
                # An empty form input arrives as "", which means "not given".
                taxpayer = TaxpayerInput(**{k: v or None for k, v in fields.items()})
            except ValidationError as exc:
                raise ApiError(
                    "invalid_request", fields=_safe_field_errors(exc.errors())
                ) from None
            client = _client_key(request.scope, settings.behind_cloud_run)
            prepared = runner.run(client, taxpayer, contents)
            entry |= {"outcome": "ok", "model_calls": prepared.outcome["model_calls"]}
            return prepared
        except Exception as raw:
            # An unexpected exception becomes a plain 500 here, because left to
            # reach the server it would be logged with its message, and messages
            # can quote what was uploaded.
            exc = (
                raw
                if isinstance(raw, ApiError)
                else ApiError("internal", error_class=type(raw).__name__)
            )
            entry["outcome"] = exc.code
            entry |= {k: exc.detail[k] for k in LOG_ONLY if k in exc.detail}
            raise exc from None
        finally:
            entry["ms"] = round((time.perf_counter() - started) * 1000)
            log.info(json.dumps(entry))

    # Plain `def`, so each waits for its child process on a worker thread and
    # the event loop stays free to answer everyone else.
    @app.post(
        "/returns",
        summary="Prepare a return",
        description=(
            "Returns the figures as JSON with the filled form in `pdf_base64`, or just "
            "the PDF when asked for with `Accept: application/pdf`."
        ),
        response_model=None,
    )
    def prepare_return(
        request: Request,
        documents: Documents,
        first_name: Text,
        last_name: Text,
        ssn: Text,
        street: Text,
        city: Text,
        state: Text,
        zip_code: Text,
        filing_status: Annotated[FilingStatus, Form()] = FilingStatus.SINGLE,
        apartment: OptionalText = None,
        spouse_first_name: OptionalText = None,
        spouse_last_name: OptionalText = None,
        spouse_ssn: OptionalText = None,
    ) -> Response | dict[str, Any]:
        prepared = _prepare(
            request,
            documents,
            first_name=first_name,
            last_name=last_name,
            ssn=ssn,
            street=street,
            apartment=apartment,
            city=city,
            state=state,
            zip_code=zip_code,
            filing_status=filing_status,
            spouse_first_name=spouse_first_name,
            spouse_last_name=spouse_last_name,
            spouse_ssn=spouse_ssn,
        )
        if "application/pdf" in request.headers.get("accept", ""):
            return Response(
                prepared.pdf,
                media_type="application/pdf",
                headers={"Content-Disposition": 'attachment; filename="f1040-filled.pdf"'},
            )
        return {
            **prepared.outcome,
            "pdf_base64": base64.b64encode(prepared.pdf).decode("ascii"),
        }

    @app.get("/samples/{name}", summary="A made-up document to try it with")
    def sample(name: str) -> Response:
        if name not in samples:
            return JSONResponse({"error": "not_found", "message": "No such sample."}, 404)
        return Response(samples[name], media_type="application/pdf")

    # Not /healthz: Google reserves some paths ending in z on run.app.
    @app.get("/health", include_in_schema=False)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()

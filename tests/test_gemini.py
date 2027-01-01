"""GeminiClient against a fake transport: no network, no Google account."""

from __future__ import annotations

import json
from decimal import Decimal

import httpx
import pytest
from google.auth.exceptions import DefaultCredentialsError
from google.oauth2.credentials import Credentials

from taxorchestra import worker
from taxorchestra.agents.extraction import AnyDocument, ExtractionAgent
from taxorchestra.agents.mapping import MappingProposal
from taxorchestra.llm.client import GeminiClient, LLMError, LLMUnavailable, build_client
from taxorchestra.models import W2, Form1099DIV, Form1099INT, Form1099NEC
from taxorchestra.samples import SAMPLE_1099INT, SAMPLE_SSN, SAMPLE_W2, write_text_pdf


@pytest.fixture
def gemini(monkeypatch):
    """Build a client whose HTTP calls land in `handler`, recording each request."""
    from google import genai

    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "demo-project")
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI"):
        monkeypatch.delenv(name, raising=False)
    real = genai.Client
    requests: list[httpx.Request] = []

    def make(handler) -> GeminiClient:
        def transport(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return handler(request)

        def client(**kwargs):
            options = kwargs["http_options"]
            options.httpx_client = httpx.Client(transport=httpx.MockTransport(transport))
            options.retry_options.initial_delay = options.retry_options.max_delay = 0.0
            return real(**kwargs, credentials=Credentials(token="not-a-real-token"))

        monkeypatch.setattr(genai, "Client", client)
        built = build_client("gemini")
        built.requests = requests
        return built

    return make


def answer(text: str, reason: str = "STOP") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": reason}
            ]
        },
    )


EXAMPLES = [
    SAMPLE_W2,
    SAMPLE_1099INT,
    Form1099DIV(payer_name="P", payer_tin="00-1", ordinary_dividends=Decimal("12.50")),
    Form1099NEC(payer_name="P", payer_tin="00-1", nonemployee_compensation=Decimal("900")),
    MappingProposal(semantic_key="ssn", field_type="ssn", confidence=0.9, rationale="r"),
    AnyDocument(form="1099-int", form_1099_int=SAMPLE_1099INT),
]


@pytest.mark.parametrize("record", EXAMPLES, ids=lambda r: type(r).__name__)
def test_every_schema_round_trips(gemini, record) -> None:
    client = gemini(lambda _: answer(record.model_dump_json()))
    assert client.parse(system="s", user="u", schema=type(record), pdf=b"%PDF-") == record

    request = client.requests[0]
    body = json.loads(request.content)
    assert request.url.host == "aiplatform.googleapis.com"
    assert "/projects/demo-project/locations/global/" in request.url.path
    # The document goes ahead of the question, which is the order Google advises.
    assert "application/pdf" in json.dumps(body["contents"][0]["parts"][0]["inlineData"])
    assert body["generationConfig"]["maxOutputTokens"] == GeminiClient.MAX_TOKENS


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}), "declined"),
        (httpx.Response(200, json={}), "no answer"),
        (answer("", reason="SPII"), "stopped early"),
        (answer('{"kind": "w2"', reason="MAX_TOKENS"), "stopped early"),
        (httpx.Response(400, json={"error": {"code": 400, "message": "bad PDF"}}), "400"),
    ],
)
def test_failures_become_llm_errors(gemini, response, message) -> None:
    with pytest.raises(LLMError, match=message) as caught:
        gemini(lambda _: response).parse(system="s", user="u", schema=W2)
    assert not isinstance(caught.value, LLMUnavailable)


def test_a_bad_answer_is_not_quoted(gemini) -> None:
    bad = SAMPLE_W2.model_dump(mode="json") | {"wages": "$92,450", "employee_ssn": SAMPLE_SSN}
    with pytest.raises(LLMError) as caught:
        gemini(lambda _: answer(json.dumps(bad))).parse(system="s", user="u", schema=W2)
    assert str(caught.value) == "model output did not match W2"


def test_a_timeout_is_retried_once(gemini) -> None:
    def slow(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    client = gemini(slow)
    with pytest.raises(LLMUnavailable, match="network error"):
        client.parse(system="s", user="u", schema=Form1099INT)
    assert len(client.requests) == 2


def test_missing_credentials(gemini, monkeypatch) -> None:
    client = gemini(lambda _: answer("{}"))

    def missing(**_: object) -> None:
        raise DefaultCredentialsError("none found")

    monkeypatch.setattr(client._client.models, "generate_content", missing)
    with pytest.raises(LLMUnavailable, match="credentials"):
        client.parse(system="s", user="u", schema=W2)


def test_a_project_is_required(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "would-bill-someone-else")
    with pytest.raises(LLMError, match="GOOGLE_CLOUD_PROJECT"):
        build_client("gemini")


def test_it_reads_a_document_the_patterns_cannot(gemini, tmp_path) -> None:
    scan = write_text_pdf(tmp_path / "scan.pdf", [("illegible", 12)])
    reply = AnyDocument(form="w2", w2=SAMPLE_W2)
    client = gemini(lambda _: answer(reply.model_dump_json()))
    result = ExtractionAgent(client).extract(scan)
    assert result.document == SAMPLE_W2
    assert "gemini" in result.notes


def test_a_failing_service_is_not_blamed_on_the_document(gemini, tmp_path, monkeypatch) -> None:
    """A missing permission used to read as "not recognised as a W-2"."""
    scan = write_text_pdf(tmp_path / "scan.pdf", [("illegible", 12)])
    denied = httpx.Response(403, json={"error": {"code": 403, "message": SAMPLE_SSN}})
    client = gemini(lambda _: denied)
    monkeypatch.setattr("taxorchestra.llm.client.build_client", lambda _: client)
    outcome = worker.run({"extraction_provider": "gemini", "document_paths": [str(scan)]})
    assert outcome == {
        "ok": False,
        "code": "reader_unavailable",
        "document": 1,
        "error_class": "403",
        "model_calls": 1,
    }

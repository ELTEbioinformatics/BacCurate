import json
import logging
from collections.abc import Mapping

import httpx
import pytest

from baccurate.adapters.llm.diagnostics import (
    LLMFailureCategory,
    LLMObservability,
    ObservedLLMTransport,
    observe_llm_call,
)


def _send(
    transport: ObservedLLMTransport,
    url: str = "https://llm.example/v1/chat",
    *,
    headers: Mapping[str, str] | None = None,
    content: bytes = b'{"messages": [{"role": "user", "content": "hi"}]}',
) -> httpx.Response:
    request = httpx.Request("POST", url, headers=headers or {}, content=content)
    return transport.handle_request(request)


def test_observability_snapshot_aggregates_targets_models_usage_and_cache_hits():
    responses = iter(
        [
            httpx.Response(
                200,
                json={
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    }
                },
            ),
            httpx.Response(503, json={"error": "busy"}),
            httpx.Response(200, json={"choices": []}),
            httpx.Response(200, json={"usage": {"prompt_tokens": 4, "total_tokens": 4}}),
        ]
    )
    transport = ObservedLLMTransport(httpx.MockTransport(lambda _req: next(responses)))
    observability = LLMObservability({"isolation_source": "model-a", "location": "model-b"})
    observability.start()
    try:
        with observe_llm_call(
            accession="SAMN1", target="isolation_source", model="model-a"
        ) as call:
            _send(transport)
            call.accepted()

        with observe_llm_call(accession="SAMN2", target="location", model="model-b") as call:
            _send(transport)  # 503 -> http_server_error
            _send(transport)  # 200 without usage (rejected by validation)
            _send(transport)  # 200 with usage (accepted)
            call.accepted()

        snapshot = observability.snapshot(cache_hits={"isolation_source": 3, "location": 2})
    finally:
        observability.close()

    by_entry = {
        (entry["target"], entry["model"]): entry for entry in snapshot["by_target_and_model"]
    }

    iso = by_entry[("isolation_source", "model-a")]
    assert iso["attempts"] == 1
    assert iso["successes"] == 1
    assert iso["failures"] == {}
    assert iso["retries"] == 0
    assert iso["cache_hits"] == 3
    assert iso["token_usage"] == {
        "reported_calls": 1,
        "unavailable_calls": 0,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }

    loc = by_entry[("location", "model-b")]
    assert loc["attempts"] == 3
    assert loc["successes"] == 1
    assert loc["failures"] == {
        LLMFailureCategory.HTTP_SERVER_ERROR: 1,
        LLMFailureCategory.INVALID_MODEL_RESPONSE: 1,
    }
    assert loc["retries"] == 2
    assert loc["cache_hits"] == 2
    assert loc["token_usage"] == {
        "reported_calls": 1,
        "unavailable_calls": 1,
        "prompt_tokens": 4,
        "completion_tokens": 0,
        "total_tokens": 4,
    }

    aggregate = snapshot["aggregate"]
    assert aggregate["attempts"] == 4
    assert aggregate["successes"] == 2
    assert aggregate["failures"] == {
        LLMFailureCategory.HTTP_SERVER_ERROR: 1,
        LLMFailureCategory.INVALID_MODEL_RESPONSE: 1,
    }
    assert aggregate["retries"] == 2
    assert aggregate["cache_hits"] == 5
    assert aggregate["duration_seconds"] == pytest.approx(
        round(iso["duration_seconds"] + loc["duration_seconds"], 6), abs=1e-5
    )
    assert aggregate["token_usage"] == {
        "reported_calls": 2,
        "unavailable_calls": 1,
        "prompt_tokens": 14,
        "completion_tokens": 5,
        "total_tokens": 19,
    }


def test_failed_uses_minimum_one_while_validation_retries_exhausted_uses_pending_only():
    transport = ObservedLLMTransport(httpx.MockTransport(lambda _req: httpx.Response(200, json={})))
    observability = LLMObservability({"isolation_source": "model-a"})
    observability.start()
    try:
        with observe_llm_call(
            accession="SAMN1", target="isolation_source", model="model-a"
        ) as call:
            call.failed(LLMFailureCategory.UNEXPECTED)

        with observe_llm_call(
            accession="SAMN2", target="isolation_source", model="model-a"
        ) as call:
            _send(transport)
            _send(transport)
            call.failed(LLMFailureCategory.INVALID_MODEL_RESPONSE)

        with observe_llm_call(
            accession="SAMN3", target="isolation_source", model="model-a"
        ) as call:
            _send(transport)
            _send(transport)
            call.validation_retries_exhausted()

        with observe_llm_call(
            accession="SAMN4", target="isolation_source", model="model-a"
        ) as call:
            call.validation_retries_exhausted()

        snapshot = observability.snapshot()
    finally:
        observability.close()

    failures = snapshot["aggregate"]["failures"]
    assert failures[LLMFailureCategory.UNEXPECTED] == 1
    assert failures[LLMFailureCategory.INVALID_MODEL_RESPONSE] == 4


def test_trace_logging_redacts_secrets_and_deduplicates_system_prompt(caplog):
    secret = "sk-super-secret-token"
    body = json.dumps(
        {
            "model": "model-a",
            "messages": [
                {"role": "system", "content": f"System rules with {secret}"},
                {"role": "user", "content": f"Sample with {secret}"},
            ],
        }
    ).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/fail"):
            raise httpx.ReadTimeout(f"timeout for {secret}")
        return httpx.Response(
            200,
            headers={"x-api-key": "unlisted-key"},
            json={"answer": f"ok {secret}"},
        )

    transport = ObservedLLMTransport(
        httpx.MockTransport(handler),
        configured_secrets={secret},
    )
    observability = LLMObservability({"isolation_source": "model-a"}, trace_enabled=True)
    observability.start()
    try:
        with caplog.at_level(logging.DEBUG, logger="baccurate.llm_trace"):
            with observe_llm_call(
                accession="SAMN1", target="isolation_source", model="model-a"
            ) as call:
                _send(
                    transport,
                    url=f"https://user:pass@llm.example/v1/chat?key={secret}",
                    headers={"Authorization": f"Bearer {secret}", "X-Note": secret},
                    content=body,
                )
                _send(
                    transport,
                    url="https://llm.example/v1/chat",
                    content=body,
                )
                call.accepted()

            with (
                observe_llm_call(accession="SAMN2", target="isolation_source", model="model-a"),
                pytest.raises(httpx.ReadTimeout),
            ):
                _send(transport, url="https://llm.example/v1/fail", content=body)
    finally:
        observability.close()

    messages = [record.getMessage() for record in caplog.records]
    assert all(secret not in message for message in messages)
    system_prompt_logs = [m for m in messages if m.startswith("LLM system prompt id=")]
    assert len(system_prompt_logs) == 1
    assert "<redacted>" in system_prompt_logs[0]

    trace_payloads = [
        json.loads(m.removeprefix("LLM trace ")) for m in messages if m.startswith("LLM trace ")
    ]
    assert len(trace_payloads) == 3
    assert trace_payloads[0]["request_headers"]["authorization"] == "<redacted>"
    assert trace_payloads[0]["request_headers"]["x-note"] == "<redacted>"
    assert trace_payloads[0]["response_headers"]["x-api-key"] == "<redacted>"
    assert (
        trace_payloads[0]["endpoint"]
        == "https://<redacted>:<redacted>@llm.example/v1/chat?key=%3Credacted%3E"
    )
    assert trace_payloads[2]["exception"] == {
        "type": "ReadTimeout",
        "details": "timeout for <redacted>",
    }

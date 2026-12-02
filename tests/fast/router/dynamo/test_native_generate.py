import asyncio
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config
from tests.fast.ray.rollout.conftest import make_args

from miles.rollout.base_types import GenerateFnInput
from miles.rollout.generate_hub.single_turn import generate
from miles.router.dynamo.api_client import GenerateProtocolError, decode_response, post_generate
from miles.utils.args.runtime import RolloutConfig
from miles.utils.http_utils import _post
from miles.utils.types import Sample


def chunk(token, count, *, text="x", terminal=False):
    return (
        "data: "
        + json.dumps(
            {
                "output_ids": [token],
                "text": text,
                "meta_info": {
                    "id": "request",
                    "completion_tokens": count,
                    "prompt_tokens": 1,
                    "output_token_logprobs": [[-0.5, token, text]],
                    "weight_version": "2",
                    "finish_reason": {"type": "stop"} if terminal else None,
                },
            }
        )
        + "\n\n"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("first_failure", ["truncated", "status", "error"])
async def test_native_retry_discards_incomplete_attempt(monkeypatch, first_failure):
    attempts = []

    def handle(request):
        attempts.append(request)
        if len(attempts) == 1:
            if first_failure == "status":
                return httpx.Response(503)
            body = chunk(99, 1)
            if first_failure == "error":
                body += 'event: error\ndata: {"error":{"message":"worker lost","code":503}}\n\n'
        else:
            body = chunk(10, 1, text="a") + chunk(11, 2, text="b", terminal=True) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)

    monkeypatch.setattr("miles.utils.http_utils.asyncio.sleep", AsyncMock())
    payload = {"input_ids": [1], "stream": True}
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        result = await _post(
            client, "http://frontend/generate", payload, response_decoder=partial(decode_response, timeout_seconds=1)
        )
    assert len(attempts) == 2
    assert result["output_ids"] == [10, 11]
    assert result["text"] == "ab"
    assert result["meta_info"]["output_token_logprobs"] == [[-0.5, 10, "a"], [-0.5, 11, "b"]]
    assert payload == {"input_ids": [1], "stream": True}


@pytest.mark.asyncio
async def test_native_transport_keeps_sixty_attempts(monkeypatch):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(503)

    monkeypatch.setattr("miles.utils.http_utils.asyncio.sleep", AsyncMock())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await _post(
                client, "http://frontend/generate", {}, response_decoder=partial(decode_response, timeout_seconds=1)
            )
    assert len(calls) == 60


@pytest.mark.asyncio
async def test_cancel_does_not_retry():
    calls = []

    async def handle(request):
        calls.append(request)
        raise asyncio.CancelledError

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(asyncio.CancelledError):
            await _post(
                client, "http://frontend/generate", {}, response_decoder=partial(decode_response, timeout_seconds=1)
            )
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_timeout_also_covers_response_headers():
    async def handle(request):
        await asyncio.Event().wait()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(TimeoutError):
            await _post(
                client,
                "http://frontend/generate",
                {},
                max_retries=1,
                response_decoder=partial(decode_response, timeout_seconds=1),
                response_timeout=0.01,
            )


@pytest.mark.asyncio
async def test_standard_generate_uses_stream_adapter_and_native_sample_mapping(monkeypatch):
    requests = []

    def handle(request):
        requests.append(request)
        body = chunk(10, 1, text="answer", terminal=True) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)

    args = make_args(
        dynamo_config=SimpleNamespace(request_timeout_seconds=1),
        sglang_api_key="local-key",
        sglang_router_ip="frontend",
        sglang_router_port=8000,
    )
    state = SimpleNamespace(args=args, processor=None, tokenizer=SimpleNamespace(encode=lambda *a, **k: [1]))
    sample = Sample(prompt="question")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        monkeypatch.setattr("miles.utils.http_utils._rollout_client", lambda: client)
        output = await generate(
            GenerateFnInput(state=state, sample=sample, sampling_params={"max_new_tokens": 2}, evaluation=False)
        )
    assert output.samples is sample
    assert sample.tokens == [1, 10]
    assert sample.rollout_log_probs == [-0.5]
    assert sample.status is Sample.Status.COMPLETED
    assert json.loads(requests[0].content)["stream"] is True
    assert requests[0].headers["Authorization"] == "Bearer local-key"


@pytest.mark.asyncio
async def test_abort_echo_is_not_appended_twice():
    abort = {
        "output_ids": [10],
        "text": "a",
        "meta_info": {
            "id": "request",
            "completion_tokens": 1,
            "output_token_logprobs": [[-0.5, 10, "a"]],
            "finish_reason": {"type": "abort"},
        },
    }
    response = httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text=chunk(10, 1, text="a") + "data: " + json.dumps(abort) + "\n\ndata: [DONE]\n\n",
    )
    output = await decode_response(response, timeout_seconds=1)
    assert output["text"] == "a"
    assert output["output_ids"] == [10]
    assert output["meta_info"]["output_token_logprobs"] == [[-0.5, 10, "a"]]


@pytest.mark.asyncio
async def test_generate_from_typed_rollout_config_over_http(monkeypatch):
    """Two concurrent Miles calls cross a real socket; only token generation is simulated."""

    async def generate_stream(request):
        payload = await request.json()
        assert request.headers["Authorization"] == "Bearer local-key"
        assert payload["stream"] and payload["return_logprob"]
        token = payload["input_ids"][-1] + 1
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(chunk(token, 1).encode())
        await asyncio.sleep(0)
        await response.write(chunk(token + 1, 2, terminal=True).encode() + b"data: [DONE]\n\n")
        return response

    app = web.Application()
    app.router.add_post("/generate", generate_stream)
    parsed = parse_fsdp_test_config(
        "--router",
        "dynamo",
        "--dynamo-config",
        str(Path(__file__).resolve().parents[4] / "examples/dynamo_sidecar/dynamo.json"),
        "--rollout-num-gpus",
        "1",
        "--sglang-api-key",
        "local-key",
    )
    args = RolloutConfig.slice_from(parsed)
    state = SimpleNamespace(
        args=args, processor=None, tokenizer=SimpleNamespace(encode=lambda prompt, **kw: [int(prompt)])
    )
    async with TestServer(app) as frontend, httpx.AsyncClient() as client:
        monkeypatch.setattr("miles.utils.http_utils._rollout_client", lambda: client)

        async def run(prompt):
            sample = Sample(prompt=str(prompt))
            result = await generate(
                GenerateFnInput(state=state, sample=sample, sampling_params={"max_new_tokens": 2}, evaluation=False),
                url=str(frontend.make_url("/generate")),
            )
            assert result.samples.tokens == [prompt, prompt + 1, prompt + 2]
            assert result.samples.rollout_log_probs == [-0.5, -0.5]
            assert result.samples.status is Sample.Status.COMPLETED

        await asyncio.gather(run(8), run(41))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("matched", "keep_stop", "text"),
    [(11, False, "a"), (11, True, "ab"), ("a", False, ""), ("a", True, "a")],
)
async def test_token_only_response_respects_stop_trim(monkeypatch, matched, keep_stop, text):
    args = make_args(dynamo_config=SimpleNamespace(request_timeout_seconds=1))
    result = {"output_ids": [10, 11], "meta_info": {"finish_reason": {"type": "stop", "matched": matched}}}
    monkeypatch.setattr("miles.router.dynamo.api_client.post", AsyncMock(return_value=result))

    def decode(ids, *, skip_special_tokens, spaces_between_special_tokens):
        assert not skip_special_tokens and spaces_between_special_tokens
        return "".join({10: "a", 11: "b"}[i] for i in ids)

    output = await post_generate(
        args,
        "http://frontend/generate",
        {"sampling_params": {"no_stop_trim": keep_stop, "skip_special_tokens": False}},
        tokenizer=SimpleNamespace(decode=decode),
    )
    assert output["output_ids"] == [10, 11]
    assert output["text"] == text


@pytest.mark.asyncio
async def test_requested_logprobs_must_cover_all_rollout_tokens(monkeypatch):
    args = make_args(dynamo_config=SimpleNamespace(request_timeout_seconds=1))
    result = {"output_ids": [10], "text": "a", "meta_info": {"finish_reason": {"type": "length"}}}
    monkeypatch.setattr("miles.router.dynamo.api_client.post", AsyncMock(return_value=result))
    with pytest.raises(GenerateProtocolError, match="requested logprobs"):
        await post_generate(args, "http://frontend/generate", {"return_logprob": True}, tokenizer=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_pool", [True, False])
async def test_only_the_empty_discovery_404_is_retryable(monkeypatch, empty_pool):
    message = "no generate-capable model is registered" if empty_pool else "unknown route"
    responses = [
        httpx.Response(404, json={"error": {"message": message}}),
        httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=chunk(10, 1, terminal=True) + "data: [DONE]\n\n"
        ),
    ]
    monkeypatch.setattr("miles.utils.http_utils.asyncio.sleep", AsyncMock())
    args = make_args(dynamo_config=SimpleNamespace(request_timeout_seconds=1))
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: responses.pop(0))) as client:
        monkeypatch.setattr("miles.utils.http_utils._rollout_client", lambda: client)
        request = post_generate(args, "http://frontend/generate", {}, tokenizer=None)
        if empty_pool:
            assert (await request)["output_ids"] == [10]
        else:
            with pytest.raises(httpx.HTTPStatusError, match="unknown route"):
                await request
            assert len(responses) == 1

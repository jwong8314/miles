"""CPU smoke test for Miles against a native Dynamo frontend and replaceable mock workers."""

import asyncio
import json
import os
import random
import socket
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config
from transformers import AutoTokenizer

from miles.router.dynamo.api_client import post_generate
from miles.router.dynamo.config import Address
from miles.router.dynamo.frontend import frontend_env, frontend_launch
from miles.utils.args.runtime import RolloutConfig


def _port(used):
    # The native system listener accepts signed 16-bit ports.
    for port in random.sample(range(16000, 30000), 100):
        if port in used:
            continue
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
        used.add(port)
        return port
    raise RuntimeError("no free loopback port")


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@pytest.mark.asyncio
async def test_native_kv_frontend_with_worker_replacement(tmp_path):
    model = os.getenv("MILES_DYNAMO_SMOKE_MODEL")
    if not model:
        pytest.skip("set MILES_DYNAMO_SMOKE_MODEL to a local Hugging Face model directory")

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    manifest = Path(__file__).resolve().parents[2] / "examples/dynamo_sidecar/dynamo.json"
    config = json.loads(manifest.read_text())
    config.update(discovery={"backend": "file", "root": str(tmp_path / "discovery")}, nats_server=None)
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(config))
    args = RolloutConfig.slice_from(
        parse_fsdp_test_config("--router", "dynamo", "--dynamo-config", str(config_file), "--rollout-num-gpus", "1")
    )
    cfg = args.dynamo_config
    ports = set()
    address = Address(host="127.0.0.1", port=_port(ports))
    env = frontend_env(cfg, inherited_env=os.environ)
    env.update(DYN_SYSTEM_HOST=address.host, DYN_TCP_RPC_HOST=address.host, HF_HUB_OFFLINE="1")

    with ExitStack() as stack:

        def start(name, argv):
            log = stack.enter_context((tmp_path / f"{name}.log").open("w"))
            proc = subprocess.Popen(
                argv, env={**env, "DYN_SYSTEM_PORT": str(_port(ports))}, stdout=log, stderr=subprocess.STDOUT
            )
            stack.callback(_stop, proc)
            return proc

        frontend = start("frontend", frontend_launch(cfg, address=address, interpreter_prefix=[sys.executable]))

        def start_worker(name, tokens):
            trace = tmp_path / f"{name}.jsonl"
            trace.write_text(
                "".join(
                    json.dumps({"request_id": rid, "output_length": len(tokens), "output_token_ids": tokens}) + "\n"
                    for rid in ("warmup", "warm-hit", "after-removal")
                )
            )
            return start(
                name,
                [
                    sys.executable,
                    "-m",
                    "dynamo.mocker",
                    "--model-path",
                    model,
                    "--model-name",
                    "miles-smoke",
                    "--engine-type",
                    "sglang",
                    "--sglang-generate",
                    "--endpoint",
                    f"dyn://{cfg.namespace}.backend.generate",
                    "--response-replay-trace-path",
                    str(trace),
                    "--speedup-ratio",
                    "100",
                ],
            )

        async def generate(rid, expected):
            output = await post_generate(
                args,
                address.url + "/generate",
                {
                    "rid": rid,
                    "input_ids": list(range(101, 357)),
                    "return_logprob": True,
                    "sampling_params": {"max_new_tokens": len(expected), "ignore_eos": True},
                },
                tokenizer=tokenizer,
            )
            assert output["output_ids"] == expected
            assert [pair[1] for pair in output["meta_info"]["output_token_logprobs"]] == expected
            assert output["text"] == tokenizer.decode(expected, skip_special_tokens=True)
            assert output["meta_info"]["finish_reason"]["type"] == "length"

        async with httpx.AsyncClient(timeout=2) as client:

            async def wait_for_workers(workers, *, cached=False):
                # Query the frontend's index so the next call cannot race discovery or KV publication.
                async with asyncio.timeout(60):
                    while True:
                        assert all(p.poll() is None for p in [frontend, *workers]), f"see logs in {tmp_path}"
                        try:
                            result = await client.get(address.url + "/metrics")
                            if result.is_success:
                                samples = [
                                    s for family in text_string_to_metric_families(result.text) for s in family.samples
                                ]
                                registered = sum(
                                    s.value for s in samples if s.name == "dynamo_component_router_worker_registered"
                                )
                                stored = any(
                                    s.value > 0
                                    and s.name == "dynamo_component_kv_cache_events_applied_total"
                                    and s.labels.get("event_type") == "stored"
                                    and s.labels.get("status") == "ok"
                                    for s in samples
                                )
                                if registered == len(workers) and (not cached or stored):
                                    return
                        except httpx.HTTPError:
                            pass
                        await asyncio.sleep(0.2)

            warm_tokens, cold_tokens = [101, 202, 303], [404, 505, 606]
            async with asyncio.timeout(180):
                warm = start_worker("warm", warm_tokens)
                await wait_for_workers([warm])
                await generate("warmup", warm_tokens)
                cold = start_worker("cold", cold_tokens)
                await wait_for_workers([warm, cold], cached=True)
                await generate("warm-hit", warm_tokens)
                _stop(warm)
                await wait_for_workers([cold])
                await generate("after-removal", cold_tokens)

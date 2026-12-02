# Miles-managed Dynamo sidecar

Miles owns the rollout and training lifecycle. The Dynamo frontend places each
generation request on an SGLang worker using its KV-cache and load signals.
This fork builds on [Andy Dai’s native sidecar integration](https://github.com/AndyDai-nv/miles/tree/16484a49875dc2a4cb17ba0fa39e9bf8f3a23a92).

## CPU smoke test

In a Linux Miles test environment with Python 3.12, install the Dynamo frontend
and runtime. The smoke test uses release 1.6.0 for the frontend and its CPU
worker simulator. Point it at a local Hugging Face directory containing the
model configuration and tokenizer. The test ran with Qwen3-0.6B.

```bash
python -m pip install 'ai-dynamo==1.6.0' 'ai-dynamo-runtime==1.6.0'
MILES_DYNAMO_SMOKE_MODEL=/models/Qwen3-0.6B python -m pytest -q tests/manual/test_dynamo_mocker.py
```

The test warms a 256-token prefix on worker A, starts worker B, and waits for
the native frontend to report two registered workers and an indexed KV event.
It sends the same prefix again and checks that A serves it. After A exits, it
checks that B serves the next request through the same frontend. The workers
replay distinct outputs so their identities can be checked from the returned
tokens. The test also verifies logprobs, decoded text and the finish reason.
It uses local file discovery. Process logs are in the pytest temporary directory.

## GPU training and routing comparison

Build SGLang from `AndyDai-nv/sglang` at the revision in `dynamo.json`:
**sglang-miles** plus [native gRPC authentication](https://github.com/sgl-project/sglang/pull/45208).
Include its native gRPC extension (`SGLANG_BUILD_RUST_EXTS=grpc`).
This SGLang revision requires PyTorch 2.14.1; use matching CUDA 13 training
extensions from Miles' `cu130-torch214-x86_64` wheels release on x86-64.
Match FlashInfer's Python, cubin and JIT-cache versions (0.7.1). For this
Qwen3 recipe, retain Miles' Transformers 5.12.1 and tokenizers 0.22.2:
Transformers 5.19 conflicts with Miles' HF aliases. This overrides SGLang's
declared package pins and is not validation for other model families.
Build Dynamo's Python bindings and root package from `AndyDai-nv/dynamo` at
the manifest revision: this includes the still-unmerged admission PRs and
authenticated HTTP and native gRPC forwarding. Do not install Dynamo's `[sglang]`
extra over the SGLang-miles build. Pins record required builds; Miles does
not verify the installed binaries' Git revisions.

Provide converted Qwen3-4B weights, DAPO data, etcd and NATS. Set a unique
namespace and reachable service addresses in `dynamo.json`. Use a trusted
private network for the frontend and sidecar admission listeners. The pinned
Dynamo runtime requires the allocated sidecar system port to be at most 32767.
`--sglang-api-key` authenticates engine HTTP and every native gRPC call;
it does not add authentication to the frontend or admission listeners.
Pass it through the launcher's `--extra-args` for both comparison runs.

```bash
python scripts/run_qwen3_4b_dynamo.py --router dynamo --output-dir /data/parity/dynamo
python scripts/run_qwen3_4b_dynamo.py --router cache_aware --output-dir /data/parity/cache-aware
```

Run sequentially on the same eight GPUs with identical checkpoints, data and
seed. Miles allocates four training GPUs and two TP2 engines, starts the frontend,
and launches each sidecar via SGLang `--sidecar dynamo.sglang.sidecar`.
No external engine list, standalone sidecar process or special rollout function
is needed. Direct training launches select `--router dynamo --dynamo-config ...`;
the comparison launcher selects the router automatically.
Add `--extra-args '--use-fault-tolerance'` for a separate recovery run.
Compare end-to-end wall-clock timing and per-rollout rewards. Record startup
separately, along with exact revisions and runtime settings.

Frontend/sidecar native options go in their `extra_args` or `env`; namespace,
transport, authentication and allocated listeners remain Miles-owned. TP and DP
settings use the native SGLang configuration, including per-group overrides;
Miles reserves a KV-event publisher port for each DP rank. The first revision
supports one aggregated model; snapshot evaluation, batched prefill scoring,
fully-async colocation and SMG routing-key policies are rejected.

Admission withdraws discovery membership before the native weight-update session
and verifies the trainer version before readmission. It is not a router-cache
convergence barrier or per-request execution fence: native pause/update/resume
still owns execution safety. Lost sidecar grants feed the native FT health checker.

In `--debug-rollout-only` mode, readmission can use the engine-reported weight
version when there is no completed trainer version. Normal training still
requires the trainer's completed version, including its first update; once a
trainer version is established it cannot be replaced by an absent one.
The initial admission-status handshake tolerates a route-startup 404 within the
control deadline. Missing routes after session establishment and mutation 404s
remain errors.

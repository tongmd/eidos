# External Benchmark Adapters for Eidos · 格物

> **Benchmarking principle**: Real scientific evaluation should adapt established, peer-reviewed third-party benchmarks rather than relying solely on custom synthetic tests. The built-in `eidos bench` command serves as a fast, deterministic Rust **regression & ablation harness**; the adapters in this directory connect Eidos to real external benchmarks via Eidos's versioned **`JsonlSubprocessOracle` v1** protocol.

## Protocol (`JsonlSubprocessOracle` v1)

Every adapter reads one JSON line from `stdin`:

```json
{"version": 1, "id": "<blake3-question-id>", "action": {"x": 2.5}}
```

and writes one JSON line to `stdout`:

```json
{"version": 1, "id": "<blake3-question-id>", "measurement": {"outcome": 1.84, "noise_model": {"Gaussian": {"sigma": 0.25}}}}
```

Errors are isolated cleanly as `{"version": 1, "id": "...", "error": "..."}` so infrastructure failures map to `Verdict::ExecutionError` rather than falsely falsifying a scientific hypothesis.

---

## Supported Upstream Benchmarks

| Adapter | Upstream Benchmark | Domain / Focus | Setup |
| --- | --- | --- | --- |
| [`boxinggym_oracle.py`](boxinggym_oracle.py) | [kanishkg/boxing-gym](https://github.com/kanishkg/boxing-gym) (ICLR 2025) | Active experimental design & theory revision across 10 PyMC generative environments (`dugongs`, `lotka_volterra`, `peregrines`, `hyperbolic_temporal_discount`, `survival_analysis`, `irt`, `death_process`, `location_finding`, `emotion`, `moral_machines`) | `git clone https://github.com/kanishkg/boxing-gym && pip install -e boxing-gym` |
| [`feynman_srbench_oracle.py`](feynman_srbench_oracle.py) | [SJ001/AI-Feynman](https://github.com/SJ001/AI-Feynman) / [deep-symbolic-mathematics/llm-srbench](https://github.com/deep-symbolic-mathematics/llm-srbench) | Physics symbolic equation discovery & OOD equation recovery (with optional piecewise phase-shift wrapper) | Supply upstream CSV equation table or `llm-srbench` data directory |
| [`discoverybench_oracle.py`](discoverybench_oracle.py) | [allenai/discoverybench](https://github.com/allenai/discoverybench) (AI2) | Real-world CSV data-driven hypothesis discovery & statistical intervention queries | `git clone https://github.com/allenai/discoverybench` and pass `--task-dir` |

## Quick Protocol Smoke Test

```sh
# Test Feynman / SRBench adapter on an official equation file or formula spec
printf '{"version":1,"id":"0000000000000000000000000000000000000000000000000000000000000000","action":{"m":2.0,"g":9.8,"h":3.0}}\n' \
  | python3 adapters/feynman_srbench_oracle.py --equation "m * g * h" --sigma 0.0

# Test BoxingGym adapter (once boxing-gym is installed in your Python env)
printf '{"version":1,"id":"0000000000000000000000000000000000000000000000000000000000000000","action":{"x":2.0}}\n' \
  | python3 adapters/boxinggym_oracle.py --env dugongs --seed 42
```

## Stateful BoxingGym episodes

The BoxingGym adapter also supports `--worker`. It initializes the named environment once per process and accepts successive JSONL requests until EOF. Typed intervention fields can be named after the upstream step parameters. Send `{"query":"2.0"}` as the action to use the upstream text-query interface and its observation history. For deterministic restart, supply a fixed seed and use an environment whose reset and steps are replayable.

```sh
eidos mcp --db boxinggym.redb --budget 32 --oracle-timeout-secs 120 \
  --oracle-program python3 \
  --oracle-arg adapters/boxinggym_oracle.py --oracle-arg=--worker \
  --oracle-arg=--env --oracle-arg=dugongs --oracle-arg=--seed --oracle-arg=42
```

Use `--env mock --worker` with the same protocol to exercise episode persistence without BoxingGym or NumPy. The fixture returns `2*x + turn` with a zero-based turn counter. The MCP integration test checks successive turns, idempotent retries, and continuation after reopening the ledger.

Release smoke verification used the upstream Dugongs environment with seed 42 and checked exact observation replay after restarting MCP. The isolated Python 3.11 test environment used PyMC 5.13.1 and NumPy 1.26.4.

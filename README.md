# Eidos · 格物

![Eidos · 格物](assets/eidos-banner.png)

**A universal Auto-Research Engine and Epistemic OS in Rust.** Eidos turns observations into scoped, executable hypotheses, selects informative experiments, revises the abstraction library, and records how every claim changed.

**Observation → Abstraction → Question → Search & Reorganization → Feedback**

[中文文档](README.zh-CN.md) · [Console demo](https://eidos.stonezhang.com)

## Quickstart

Install stable Rust and Python 3. Python is used by the external simulator in `eidos run`.

```sh
unset CC CXX CPPFLAGS LDFLAGS
cargo build --release
./target/release/eidos serve --seed-demo
```

Open `http://127.0.0.1:19520`. The server uses `~/.eidos/eidos.db` by default. Supply `--db` to keep runs separate and `--host` or `--port` to change the listen address.

```sh
EIDOS_DB="$(mktemp -d)/science.db"
./target/release/eidos run --db "$EIDOS_DB"
./target/release/eidos status --db "$EIDOS_DB"
./target/release/eidos replay --db "$EIDOS_DB" --at 1
./target/release/eidos replay --db "$EIDOS_DB" --at 16 --diff-from 1
./target/release/eidos export --db "$EIDOS_DB" --format dot --output library.dot
./target/release/eidos bench --episodes 80 --seed 42 --json --output benchmark.json
```

| Command | Purpose |
| --- | --- |
| `serve [--host HOST] [--port PORT] [--db PATH] [--seed-demo]` | Serve the bilingual console, REST API, and SSE cursor updates. |
| `bench [--episodes N] [--seed N] [--json] [--output PATH]` | Run the four paired native suites. `--output` writes JSON to a file. |
| `run [--db PATH] [--workdir PATH]` | Execute the Python 3 phase-transition simulator, verify artifact hashes, commit the validated structural changes, and verify replay. |
| `replay --db PATH --at SEQ [--diff-from SEQ]` | Reconstruct a past state or compare two ledger cursors. Cursor 0 is the empty ledger. |
| `export --db PATH [--format markdown\|json\|dot] [--output PATH]` | Render the head as a report, snapshot, or dependency graph. |
| `status --db PATH` | Inspect head, graph size, observations, and stopping reason. |

## Architecture

```mermaid
flowchart LR
    A["eidos · CLI and Axum console"] --> B["eidos-runtime · Tokio Wake, Rayon Sleep, SQLite WAL"]
    B --> C["eidos-core · Scoped symbolic DAG and local Bayesian frames"]
    B --> D["Oracle · command runner or versioned JSONL"]
    B --> E["BLAKE3 artifacts and replayable ledger"]
    D --> F["Simulator, instrument, or external adapter"]
```

- **Core.** Grammar-weighted MDL supplies priors in local competing frames. Each frame carries explicit unexplained mass. Noisy measurements update likelihoods in log space. Exact in-scope contradictions falsify the affected claim. Execution errors are ledger evidence about execution only.
- **Wake.** Parallel nested Monte Carlo ranks interventions by expected information gain per cost. Deterministic domains enumerate interventions where the leading hypotheses disagree. Declaring a complete finite domain enables equivalence detection. Wake stops at its information threshold, a budget limit, or the absence of an informative candidate.
- **Sleep.** Trigger diagnostics record anomalies, stagnation, and MDL bloat. Equality saturation uses `egg`. Factorization searches anti-unified subtree patterns and charges the extracted library definition against call-site savings. Scope splitting separates supporting from contradicting inputs and validates the new branch with held-out measurements. Pruning retains the full ledger history.
- **Runtime.** A bounded command channel serializes WAL writes. Committed snapshots are published through ArcSwap. Attempts are recorded before execution. Recovery closes interrupted attempts as execution errors before issuing a new query.

The built-in evaluator executes the symbolic representation. Other IR variants can be stored in the graph for adapter implementations. The version 1 JSONL adapter sends one request per process as `{"version":1,"id":"<question hash>","action":{"x":2}}` and expects the same version and ID with either `"measurement":{"outcome":4,"noise_model":"Exact"}` or an `"error"` string. The command runner sends only the intervention object, and expects the measurement object on stdout. It captures stdout, stderr, and the request as content-addressed artifacts.

## Console

- **Abstractions** shows the dependency graph, node representation and scope, lineage, supporting observations, counterexamples, and frame-local probabilities.
- **Wake–Sleep Lab** switches between the four native domains and displays ranked EIG/cost, observed values, trigger diagnostics, and belief and MDL trends. Static mode advances embedded traces recorded from the Rust engine. Live mode executes the simulator and writes to the ledger.
- **Audit Feed** expands rewrite expressions, extracted primitives, validated scope boundaries, and retired IDs. Export the selected historical state as DOT, Markdown, or JSON.
- **Replay & Bench** compares two ledger cursors and displays release measurements. Inspecting a cursor also selects it for the graph and audit views.

## External benchmark adapters (`adapters/`)

Real scientific evaluation should adapt established third-party benchmarks rather than relying only on homegrown synthetic tests. Eidos includes `JsonlSubprocessOracle` v1 adapters in [`adapters/`](adapters/README.md) for:

- **BoxingGym** ([`kanishkg/boxing-gym`](https://github.com/kanishkg/boxing-gym), ICLR 2025) — [`adapters/boxinggym_oracle.py`](adapters/boxinggym_oracle.py) across all 10 PyMC generative experimental-design environments.
- **AI-Feynman / SRBench / LLM-SRBench** ([`SJ001/AI-Feynman`](https://github.com/SJ001/AI-Feynman), [`deep-symbolic-mathematics/llm-srbench`](https://github.com/deep-symbolic-mathematics/llm-srbench)) — [`adapters/feynman_srbench_oracle.py`](adapters/feynman_srbench_oracle.py) for physics equation discovery and regime-shift wrappers over upstream CSV tables.
- **DiscoveryBench** ([`allenai/discoverybench`](https://github.com/allenai/discoverybench), AI2) — [`adapters/discoverybench_oracle.py`](adapters/discoverybench_oracle.py) for real-world CSV data-driven hypothesis testing.

## Built-in Rust regression & ablation suite (`eidos bench`)

Run on macOS arm64 with 80 episodes per suite and seed 42. Episodes share the environment seed across methods. Throughput is aggregate wall-clock throughput for each method's parallel batch. Timings vary by host and load.

- **Noisy-BOED.** AUC averages held-out predictive accuracy over the query horizon, using an absolute error tolerance of 0.25. ECE uses ten confidence bins. Query cost counts executed unit-cost queries.
- **PhaseShift-Physics.** Recovery requires predicting both phases on the independent integer grid. Latency counts additional queries after the first anomaly among recovered episodes.
- **CompoLib-Synth.** Exact observations identify each task program from the synthesis grammar. The compression ratio divides the discovered library's raw MDL by its final MDL.
- **SpecDisambig.** A one-shot success identifies the true rule after one intervention. Hard verdict accuracy compares each verification or falsification with the known oracle output.

<!-- BENCH:START -->

### Noisy-BOED

| Method | Accuracy AUC | ECE | Mean cost | Steps | Steps/s | ms/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eidos (Full Wake–Sleep) | 0.9616071428571423 | 0.045433727346259084 | 13.4375 | 1075 | 4834.943811139017 | 0.20682763627906978 |
| Random Sampling | 0.8931547619047613 | 0.03370158488147468 | 14.0 | 1120 | 105234.72276053228 | 0.009502566964285714 |
| No-Reorg (Bayesian Only) | 0.9636904761904755 | 0.04289421311917542 | 13.4875 | 1079 | 4992.523568713592 | 0.2002995050973123 |
| Uniform-Query (No BOED) | 0.9133928571428566 | 0.05039869901514505 | 14.0 | 1120 | 25602.267629418606 | 0.039059040178571425 |

### PhaseShift-Physics

| Method | Recovery rate | Latency | Steps | Steps/s | ms/step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eidos (Full Wake–Sleep) | 1.0 | 5.275 | 582 | 25165.844863462968 | 0.0397363969072165 |
| Random Sampling | 0.0 | — | 1040 | 953108.8761929899 | 0.0010491980769230767 |
| No-Reorg (Bayesian Only) | 0.0 | — | 1040 | 1133463.1003267425 | 0.0008822519230769232 |
| Uniform-Query (No BOED) | 0.9 | 6.180555555555555 | 760 | 47505.19588079947 | 0.02105032894736842 |

### CompoLib-Synth

| Method | MDL ratio | Steps | Steps/s | ms/step |
| --- | ---: | ---: | ---: | ---: |
| Eidos (Full Wake–Sleep) | 1.6455253901533378 | 480 | 6199.754781615769 | 0.16129670208333333 |
| Random Sampling | 1.0 | 480 | 26115.2248333155 | 0.038291839583333334 |
| No-Reorg (Bayesian Only) | 1.0 | 480 | 17737.32157501651 | 0.05637829791666667 |
| Uniform-Query (No BOED) | 1.6455253901533378 | 480 | 11746.340134072725 | 0.08513290000000001 |

### SpecDisambig

| Method | One-shot rate | Hard verdict accuracy | Steps | Steps/s | ms/step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eidos (Full Wake–Sleep) | 1.0 | 1.0 | 80 | 197632.36427597384 | 0.0050599 |
| Random Sampling | 0.0875 | 1.0 | 80 | 245964.64258262873 | 0.004065625000000001 |
| No-Reorg (Bayesian Only) | 1.0 | 1.0 | 80 | 187225.59748368798 | 0.00534115 |
| Uniform-Query (No BOED) | 0.1125 | 1.0 | 80 | 211198.25972633983 | 0.0047348875 |

<details>
<summary>Exact benchmark JSON</summary>

```json
{
  "episodes": 80,
  "seed": 42,
  "suites": [
    {
      "name": "Noisy-BOED",
      "methods": [
        {
          "method": "Eidos (Full Wake–Sleep)",
          "sample_efficiency_auc": 0.9616071428571423,
          "ece": 0.045433727346259084,
          "mean_query_cost": 13.4375,
          "steps": 1075,
          "steps_per_second": 4834.943811139017,
          "ms_per_step": 0.20682763627906978
        },
        {
          "method": "Random Sampling",
          "sample_efficiency_auc": 0.8931547619047613,
          "ece": 0.03370158488147468,
          "mean_query_cost": 14.0,
          "steps": 1120,
          "steps_per_second": 105234.72276053228,
          "ms_per_step": 0.009502566964285714
        },
        {
          "method": "No-Reorg (Bayesian Only)",
          "sample_efficiency_auc": 0.9636904761904755,
          "ece": 0.04289421311917542,
          "mean_query_cost": 13.4875,
          "steps": 1079,
          "steps_per_second": 4992.523568713592,
          "ms_per_step": 0.2002995050973123
        },
        {
          "method": "Uniform-Query (No BOED)",
          "sample_efficiency_auc": 0.9133928571428566,
          "ece": 0.05039869901514505,
          "mean_query_cost": 14.0,
          "steps": 1120,
          "steps_per_second": 25602.267629418606,
          "ms_per_step": 0.039059040178571425
        }
      ]
    },
    {
      "name": "PhaseShift-Physics",
      "methods": [
        {
          "method": "Eidos (Full Wake–Sleep)",
          "recovery_rate": 1.0,
          "mean_recovery_latency": 5.275,
          "steps": 582,
          "steps_per_second": 25165.844863462968,
          "ms_per_step": 0.0397363969072165
        },
        {
          "method": "Random Sampling",
          "recovery_rate": 0.0,
          "steps": 1040,
          "steps_per_second": 953108.8761929899,
          "ms_per_step": 0.0010491980769230767
        },
        {
          "method": "No-Reorg (Bayesian Only)",
          "recovery_rate": 0.0,
          "steps": 1040,
          "steps_per_second": 1133463.1003267425,
          "ms_per_step": 0.0008822519230769232
        },
        {
          "method": "Uniform-Query (No BOED)",
          "recovery_rate": 0.9,
          "mean_recovery_latency": 6.180555555555555,
          "steps": 760,
          "steps_per_second": 47505.19588079947,
          "ms_per_step": 0.02105032894736842
        }
      ]
    },
    {
      "name": "CompoLib-Synth",
      "methods": [
        {
          "method": "Eidos (Full Wake–Sleep)",
          "mdl_compression_ratio": 1.6455253901533378,
          "steps": 480,
          "steps_per_second": 6199.754781615769,
          "ms_per_step": 0.16129670208333333
        },
        {
          "method": "Random Sampling",
          "mdl_compression_ratio": 1.0,
          "steps": 480,
          "steps_per_second": 26115.2248333155,
          "ms_per_step": 0.038291839583333334
        },
        {
          "method": "No-Reorg (Bayesian Only)",
          "mdl_compression_ratio": 1.0,
          "steps": 480,
          "steps_per_second": 17737.32157501651,
          "ms_per_step": 0.05637829791666667
        },
        {
          "method": "Uniform-Query (No BOED)",
          "mdl_compression_ratio": 1.6455253901533378,
          "steps": 480,
          "steps_per_second": 11746.340134072725,
          "ms_per_step": 0.08513290000000001
        }
      ]
    },
    {
      "name": "SpecDisambig",
      "methods": [
        {
          "method": "Eidos (Full Wake–Sleep)",
          "one_shot_rate": 1.0,
          "hard_falsification_accuracy": 1.0,
          "steps": 80,
          "steps_per_second": 197632.36427597384,
          "ms_per_step": 0.0050599
        },
        {
          "method": "Random Sampling",
          "one_shot_rate": 0.0875,
          "hard_falsification_accuracy": 1.0,
          "steps": 80,
          "steps_per_second": 245964.64258262873,
          "ms_per_step": 0.004065625000000001
        },
        {
          "method": "No-Reorg (Bayesian Only)",
          "one_shot_rate": 1.0,
          "hard_falsification_accuracy": 1.0,
          "steps": 80,
          "steps_per_second": 187225.59748368798,
          "ms_per_step": 0.00534115
        },
        {
          "method": "Uniform-Query (No BOED)",
          "one_shot_rate": 0.1125,
          "hard_falsification_accuracy": 1.0,
          "steps": 80,
          "steps_per_second": 211198.25972633983,
          "ms_per_step": 0.0047348875
        }
      ]
    }
  ]
}
```

</details>

<!-- BENCH:END -->

## Verify

```sh
unset CC CXX CPPFLAGS LDFLAGS &&
cargo fmt --check &&
cargo clippy --all-targets -- -D warnings &&
cargo test &&
cargo build --release
```

MIT licensed.

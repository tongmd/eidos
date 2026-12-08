# Eidos

![Eidos](assets/eidos-banner.png)

**An Open-World Epistemic Graph Research Harness in Pure Rust.** Eidos gives autonomous research agents a living multi-scale epistemic graph connecting literature, statistical grounding, active experiment design, and demand-driven concept discovery — with zero SQLite dependencies, lock-free multi-reader snapshots, and verifiable provenance.

**Observe & Literature → Grounded Belief Propagation → Active Questioning (EIG + G-VoI) → Demand-Driven Abstraction & Regime Split → Evidence-Bound Visuals**

[Website & Request Access](https://eidos.stonezhang.com) · [中文文档](README.zh-CN.md)

## What's New in v0.3.0

- **Open-World Multi-Scale Epistemic Graphs (`eidos-graph`)**: Content-addressed (BLAKE3) nodes (`Observable`, `Literature`, `Hypothesis`, `Concept`, `Evidence`), validated reversible graph surgery (`split_scope`, `coarsen` gated by `AbstractionCertificate`, `invent_latent`), zoomable concept/mechanism projections, and evidence-bound `DynamicVizSpec` charts.
- **Pure-Rust Probabilistic & Structural Inference (`eidos-infer`)**: Behavioral-family anti-dilution log-posteriors + monotonic **Open-World Escape Mass** $P(M_{\text{open}} \mid D)$, pure-Rust conjugate & importance-sampled parametric updaters, damped directed belief propagation, parallel Nested Monte Carlo EIG + Graph Value of Information (G-VoI) with plain-English `why_it_matters` rationales, demand-driven `AbstractionAdvisor` (anti-premature-abstraction invariant), and strict failure isolation (`InfraError` / `EstimatorCollapse` never falsify scientific hypotheses).
- **Async Literature Grounding (`eidos-lit`)**: Pure-Rust `reqwest` (`rustls-tls`, zero OpenSSL) queries against arXiv, Semantic Scholar, and PubMed with offline-tested parsers.
- **Optional Pyro Grounder (`adapters/pyro_grounder.py`)**: JSONL v1 subprocess grounder using Pyro SVI (`AutoNormal` + `Trace_ELBO`) and Nested Monte Carlo EIG for nonlinear, hierarchical, and sequence-motif models (managed in an isolated `uv` venv in `adapters/`).
- **Human-First Local Research Studio (`eidos serve --seed-demo`)**: 4 calm views (*Understanding*, *Literature*, *Experiments & Visuals*, *Compare: Eidos vs. Bare*) with live SSE updates, natural-language steering, and raw math/hashes tucked in a collapsed `Provenance & Math Audit` drawer.
- **Controlled Head-to-Head Benchmark Harness (`eidos eval-compare`)**: Runs paired `bare` vs `graph-only` vs `eidos-full` evaluations on authoritative third-party suites (**BoxingGym**, **DiscoveryBench**, **AI-Feynman / SRBench**) defaulting to the `agy` CLI harness (`--harness agy|codex|dsh|qwen|zcode|mock`).

### Contamination-Free Scientific Discovery Results (Official NewtonBench ICLR 2026 & Blinded 4D Simulators)

![Eidos v0.3 Contamination-Free Scientific Discovery Results](assets/scientific-results.png)

#### 1. Official NewtonBench (ICLR 2026, `HKUST-KnowComp/NewtonBench`, 12 Counterfactual Shifted Laws across 6 Domains, `noise=1%`, `max_turns=6`)

| Model | Arm | Exact Discovery (`RMSLE <= 0.02`) | Median RMSLE | Mean RMSLE | Avg Experiments |
| --- | --- | ---: | ---: | ---: | ---: |
| `gpt-4o-mini` | Bare (`vanilla_agent`) | `0.0%` (`0/12`) | `4.3382` | `7.1490` | `29.8` |
| `gpt-4o-mini` | **Eidos v0.3** | **`58.3%` (`7/12`)** | **`0.0141` (308x lower)** | **`1.3401`** | **`16.0` (-46%)** |
| `gpt-4.1-mini` | Bare (`vanilla_agent`) | `0.0%` (`0/12`) | `3.6415` | `7.6466` | `42.3` |
| `gpt-4.1-mini` | **Eidos v0.3** | **`41.7%` (`5/12`)** | **`0.4459` (8.2x lower)** | **`1.2403`** | **`30.0` (-29%)** |
| `claude-sonnet-4-6` | Bare (`vanilla_agent`) | `41.7%` (`5/12`) | `0.0511` | `3.3357` | `44.7` |
| `claude-sonnet-4-6` | **Eidos v0.3** | **`75.0%` (`9/12`)** | **`0.00046` (111x lower)** | **`0.2471`** | `46.8` |

#### 2. Blinded 4D Real Numerical Simulators (`agy` / `gemini-4-hydrogen-low`, 12 simulations, 36 unseen 4D OOD tests + real simulator-verified interventions)

| Blinded 4D Simulator (Permuted Channels + Distractor) | Bare OOD RMSE | Eidos OOD RMSE | Bare Interv. Hit / Regret | Eidos Interv. Hit / Regret |
| --- | ---: | ---: | ---: | ---: |
| Sakaguchi–Kuramoto RK4 (64 oscillators, World 1) | `0.1277` (`R²=0.720`) | **`0.1213` (`R²=0.748`, -5.0%)** | `FAIL` / `1.168` | **`PASS` / `0.021` (56x lower)** |
| Sakaguchi–Kuramoto RK4 (64 oscillators, World 2) | `0.1794` (`R²=0.603`) | **`0.1375` (`R²=0.766`, -23.4%)** | `FAIL` / `1.316` | **`PASS` / `0.026` (51x lower)** |
| Stochastic Gene Circuit SDE (`O(400)` mRNA, World 1) | `39.87` (`R²=0.928`) | **`26.11` (`R²=0.969`, -34.5%)** | `PASS` / `0.039` | `PASS` / `0.065` |
| Stochastic Gene Circuit SDE (`O(400)` mRNA, World 2) | `15.90` (`R²=0.987`) | **`12.88` (`R²=0.991`, -19.0%)** | `PASS` / `0.054` | **`PASS` / `0.021` (-61%)** |

### Measured Head-to-Head Results (`v0.3.0`, `agy` / `gemini-4-hydrogen-low`, 27 paired runs, seed 42, budget 4)

| Suite | Metric | Bare | Graph-only | Eidos-full | Key Per-Task Finding |
| --- | --- | ---: | ---: | ---: | --- |
| **BoxingGym** (+ Pyro) | `dugongs` held-out RMSE | 0.2278 | 0.2094 | **0.1480** | **-35.1% RMSE**, better NLL (`-0.014 → -0.075`) |
| **BoxingGym** (+ Pyro) | `location_finding` RMSE | 8.7628 | **1.3414** | 2.1949 | **-75.0% RMSE** (`eidos-full`), **-84.7%** (`graph-only`) |
| **BoxingGym** (+ Pyro) | `peregrines` RMSE | **13.0866** | 87.0840 | 58.7239 | Unscaled `O(1)` priors hurt on `O(100)` count scale (honest failure mode) |
| **DiscoveryBench** | Claim accuracy / Failure isolation | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 100% accuracy & fault isolation across `worldbank`, `archaeology`, `nls_ses` |
| **AI-Feynman / SRBench** | OOD RMSE (3 tasks) | 15.5687 | 15.5682 | **14.0182** | **-10.0% OOD RMSE** & `+0.025` $R^2$ on piecewise phase-shift (`I.14.3-piecewise-regime`) |

### Release Concurrency Benchmark (`eidos bench-concurrency`, 64 readers / 16 writers)

- **Multi-workspace Epistemic Graphs**: **14.1M reads/s** (`0.042 µs` p50, `0.167 µs` p99), `469 writes/s`, `793` stale CAS writes cleanly rejected, **0 lost updates, 0 budget overspend, 0 duplicate settlements**.
- **Ledger Engine**: **86.1M reads/s** (`0.042 µs` p50, `0.292 µs` p99), `1,055 writes/s`, `93` redb group commits for `896` writes, **hash chain verified**.

## Quickstart

Install stable Rust and Python 3. Python runs the external simulator in `eidos run` and the default MCP episode fixture.

```sh
unset CC CXX CPPFLAGS LDFLAGS
cargo build --release
./target/release/eidos serve --seed-demo
```

Open `http://127.0.0.1:19520`. The server uses `~/.eidos/eidos.redb` by default. Supply `--db` to keep runs separate and `--host` or `--port` to change the listen address.

```sh
EIDOS_DB="$(mktemp -d)/science.redb"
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
| `mcp [--db PATH] [--budget N]` | Serve the five laboratory primitives over JSON-RPC stdio. |
| `bench-concurrency` | Stress the redb writer and ArcSwap readers, then verify the reopened ledger. |
| `bench [--episodes N] [--seed N] [--json] [--output PATH]` | Run the four paired native suites. `--output` writes JSON to a file. |
| `run [--db PATH] [--workdir PATH]` | Execute the Python 3 phase-transition simulator, verify artifact hashes, commit the validated structural changes, and verify replay. |
| `replay --db PATH --at SEQ [--diff-from SEQ]` | Reconstruct a past state or compare two ledger cursors. Cursor 0 is the empty ledger. |
| `export --db PATH [--format markdown\|json\|dot] [--output PATH]` | Render the head as a report, snapshot, or dependency graph. |
| `status --db PATH` | Inspect head, graph size, observations, and stopping reason. |

## Architecture

```mermaid
flowchart LR
    A["eidos · CLI and Axum console"] --> B["eidos-runtime · Tokio Wake, Rayon Sleep, redb"]
    B --> C["eidos-core · Scoped symbolic DAG and local Bayesian frames"]
    B --> D["Oracle · command runner or versioned JSONL"]
    B --> E["BLAKE3 artifacts and replayable ledger"]
    D --> F["Simulator, instrument, or external adapter"]
```

- **Core.** Grammar-weighted MDL supplies priors in local competing frames. Each frame carries explicit unexplained mass. Noisy measurements update likelihoods in log space. Exact in-scope contradictions falsify the affected claim. Execution errors are ledger evidence about execution only.
- **Wake.** Parallel nested Monte Carlo ranks interventions by expected information gain per cost. Deterministic domains enumerate interventions where the leading hypotheses disagree. Declaring a complete finite domain enables equivalence detection. Wake stops at its information threshold, a budget limit, or the absence of an informative candidate.
- **Sleep.** Trigger diagnostics record anomalies, stagnation, and MDL bloat. Equality saturation uses `egg`. Factorization searches anti-unified subtree patterns and charges the extracted library definition against call-site savings. Scope splitting separates supporting from contradicting inputs and validates the new branch with held-out measurements. Pruning retains the full ledger history.
- **Runtime.** A bounded single writer batches validated commands into durable redb transactions. Committed snapshots are published through ArcSwap. Attempts are recorded before execution. Recovery closes interrupted attempts as execution errors before issuing a new query.

The built-in evaluator executes the symbolic representation. Other IR variants can be stored in the graph for adapter implementations. The version 1 JSONL adapter sends one request per process as `{"version":1,"id":"<question hash>","action":{"x":2}}` and expects the same version and ID with either `"measurement":{"outcome":4,"noise_model":"Exact"}` or an `"error"` string. The command runner sends only the intervention object, and expects the measurement object on stdout. It captures stdout, stderr, and the request as content-addressed artifacts.

## v0.3 Stage 1 libraries

- `eidos-graph` stores content-addressed scientific records and validates reversible scope splits, coarsening, latent proposals, and evidence-bound visualizations. Undo receipts apply to the exact current graph revision, in reverse edit order. Scope predicates and grounder specs are declarations; this crate does not execute them.
- `eidos-infer` compares behavioral families against a full-support escape model, optionally updated with earlier comparable measurements. It scores questions, propagates grounded structural beliefs, and checks compression against a caller-supplied held-out likelihood budget. Proposed edges do not propagate scientific belief.
- `eidos-lit` queries arXiv, Semantic Scholar, and PubMed concurrently, returning partial results and per-provider diagnostics. Set `SEMANTIC_SCHOLAR_API_KEY`, `NCBI_API_KEY`, and `NCBI_EMAIL` if needed. Parser tests run offline.

These libraries do not yet change the v0.2 CLI, MCP toolset, or persistent ledger schema.

## v0.2 MCP laboratory

```sh
./target/release/eidos mcp --db "$EIDOS_DB" --budget 32
```

Configure that command as an MCP stdio server. The budget is set on initial database creation. The console history and MCP episode share the storage implementation and use separate histories. Give separately running processes distinct ledger paths. A legacy `.db` file can still be opened with Eidos v0.1. v0.2 creates a new `.redb` ledger.

| Tool | Example arguments |
| --- | --- |
| `submit_theory` | `{"lang":"expr","source_code":"(if (< x 0) (abs x) (* x 2))"}` |
| `rank_experiments` | `{"candidates":[{"x":2.0},{"action":{"x":3.0},"estimated_cost":2,"noise_model":{"Gaussian":{"sigma":0.5}}}]}` |
| `run_experiment` | `{"action":{"x":2.0},"idempotency_key":"experiment-1"}` |
| `inspect_ledger` | `{"query":"raw_observations","limit":5}` |
| `call_instrument` | `{"instrument":"egg_simplify","payload":{"expression":"(+ x 0)"}}` |

The default oracle is a deterministic subprocess fixture with a turn counter. Each run reserves one unit before execution. Reuse an idempotency key to retrieve a prior trial without advancing the episode. On restart the gateway replays committed actions, checks each observation, then resumes pending work. A custom worker must reproduce its episode from the same seed and actions. Use a new database for a new episode or oracle configuration. The [adapter guide](adapters/README.md) shows the BoxingGym configuration.

The writer publishes one immutable ArcSwap snapshot per commit. The snapshot includes cached regression reports, family weights, trials, and the journal head. On open, redb replay verifies the versioned BLAKE3 links and their referenced records. Exact observations compare typed values. Gaussian measurements use densities, Bernoulli uses Boolean outcomes, and Poisson uses integer counts. Ranking uses finite-support EIG or seeded Monte Carlo and reports gain per estimated cost. Duplicate families share a prior through the lowest-code-length representative. If all predictors are falsified, the residual model takes the posterior mass.

### Predictor ABI v1

`expr` compiles the arithmetic, comparison, Boolean-condition, and piecewise S-expression subset to standalone WASM. Expressions return a floating-point point prediction. Before the first observation, use inputs represented in the shared probe set, including `x`, `y`, `z`, `t`, `n`, `a`, `b`, `u`, and `v`. WAT modules can accept arbitrary intervention maps. The Rust authoring hook reports the target requirement and directs authors to WAT.

A WAT module exports `memory`, `alloc(i32) -> i32`, and `predict(i32, i32) -> i64`. The input is a typed MessagePack map from field name to value. The result packs the unsigned output pointer into the high 32 bits and the byte length into the low 32 bits. Encode one MessagePack prediction:

- `{"point": value}`
- `{"gaussian": {"mean": 0.0, "sigma": 1.0}}`
- `{"categorical": {"probs": [[value, probability], ...]}}`

The sandbox limits each input and output to 32 KiB. Every prediction gets a new store and instance, up to 16 MiB of linear memory, one million fuel, and an epoch deadline. Compiled modules are reused, imports are forbidden, and NaNs are canonicalized. `z3_divergence` accepts two expr theory IDs and numeric bounds on `x`. Eidos returns a witness only if their Wasmtime predictions differ at the proposed input.

### Concurrency stress benchmark

```sh
./target/release/eidos bench-concurrency
```

The release build on an 8-core Apple M1 Pro ran 64 snapshot reader threads and 16 writer threads. The measured interval was 0.846 s and included 73,146,240 snapshot reads and 896 committed mutations.

| Operation | Throughput | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: |
| Snapshot read | 86,488,747/s | 0.042 µs | 0.166 µs | 0.334 µs |
| Write | 1,059/s | 16.971 ms | 21.171 ms | 21.997 ms |

Write throughput counts committed mutations. Write latency measures successful theory submissions and reservations, including compilation, queueing, and commit as applicable. The ledger recorded 93 transactions, including setup. After reopening, the benchmark verified the complete hash chain, zero lost updates, zero budget overspend, and a single settlement for all retries of the shared trial.

## Console

- **Abstractions** shows the dependency graph, node representation and scope, lineage, supporting observations, counterexamples, and frame-local probabilities.
- **Wake–Sleep Lab** switches between the four native domains and displays ranked EIG/cost, observed values, trigger diagnostics, and belief and MDL trends. Static mode advances embedded traces recorded from the Rust engine. Live mode executes the simulator and writes to the ledger.
- **Audit Feed** expands rewrite expressions, extracted primitives, validated scope boundaries, and retired IDs. Export the selected historical state as DOT, Markdown, or JSON.
- **Replay & Bench** compares two ledger cursors and displays release measurements. Inspecting a cursor also selects it for the graph and audit views.

## External benchmark adapters (`adapters/`)

Real scientific evaluation should adapt established third-party benchmarks rather than relying only on homegrown synthetic tests. Eidos includes `JsonlSubprocessOracle` v1 adapters in [`adapters/`](adapters/README.md) for:

- **MLGym** ([`facebookresearch/MLGym`](https://github.com/facebookresearch/MLGym), Meta FAIR + UCSB, arXiv:2502.14499) — [`adapters/mlgym_autoresearch_eval.py`](adapters/mlgym_autoresearch_eval.py) for end-to-end real-code AutoResearch (editing real ML/DL/game-theory Python code, executing locally on CPU/Apple Silicon MPS, grading against strictly hidden test sets/opponents).
- **NewtonBench** ([`HKUST-KnowComp/NewtonBench`](https://github.com/HKUST-KnowComp/NewtonBench), ICLR 2026) — [`adapters/newtonbench_eval.py`](adapters/newtonbench_eval.py) for counterfactual noisy physical law discovery.
- **BoxingGym** ([`kanishkg/boxing-gym`](https://github.com/kanishkg/boxing-gym), ICLR 2025) — [`adapters/boxinggym_oracle.py`](adapters/boxinggym_oracle.py) across all 10 PyMC generative experimental-design environments.
- **AI-Feynman / SRBench / LLM-SRBench** ([`SJ001/AI-Feynman`](https://github.com/SJ001/AI-Feynman), [`deep-symbolic-mathematics/llm-srbench`](https://github.com/deep-symbolic-mathematics/llm-srbench)) — [`adapters/feynman_srbench_oracle.py`](adapters/feynman_srbench_oracle.py) for physics equation discovery and regime-shift wrappers over upstream CSV tables.
- **DiscoveryBench** ([`allenai/discoverybench`](https://github.com/allenai/discoverybench), AI2) — [`adapters/discoverybench_oracle.py`](adapters/discoverybench_oracle.py) for real-world CSV data-driven hypothesis testing.

### Real-Code AutoResearch Evaluation (`facebookresearch/MLGym`, zero test leakage)

Paired strictly budget-matched comparison (**8 real code executions per arm**, hidden test labels & hidden opponents isolated outside the workspace) comparing a strong Karpathy-style keep/revert loop (**Bare**) against **Eidos Epistemic Graph** (branching lineage, closed-form Bayesian Ridge factor attribution, `InfraError` isolation, `m_open` stagnation pivot, and v2 `STRONG_PRIOR_ANCHOR` + `SYNTHESIZE_BRANCHES`) on **`gpt-6-luna`** and **`deepseek-v4.1-flash`**:

![Real-Code MLGym AutoResearch Results](assets/mlgym-autoresearch-results.png)

| Model | Official MLGym Task | Baseline | Bare (8 iters) | Eidos v1 | Eidos v2 | Delta (Best Eidos − Bare) | Key Mechanistic Takeaway |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `gpt-6-luna` | `prisoners_dilemma` (Hidden 11-bot) | `2.3743` | `2.4642` | **`2.5826`** | — | **`+0.1183`** (`2.3×` gain) | `m_open=0.92` pivot broke heuristic loop → invented conditional Beta-Binomial opponent belief (`226s` vs `434s`, above MLGym `claude-3.5-sonnet` `2.567`). |
| `gpt-6-luna` | `fmnist` (PyTorch MPS CV, 10k test) | `0.7311` | `0.9155` | **`0.9238`** | — | **`+0.0083`** (`-9.8%` err) | `H3` isolated & refuted random translations; Bare bundled it on Iter 2 and dragged it through Iter 8 (`497s` vs `691s`, above MLGym `gpt-o1` `0.920`). |
| `gpt-6-luna` | `blotto` (Hidden opponent) | `-0.2504` | `0.2515` | `0.2479` | `0.2417` *(ora `0.2508`)* | `-0.0036` | Both converged on the 4-field 30-soldier concentration plateau (~`0.25`, matching MLGym `gpt-o1` `0.248`). |
| `gpt-6-luna` | `house_price` (Ames Tabular ML) | `0.8800` | **`0.9394`** | `0.8990` | `0.9172` *(ora `0.9188`)* | `-0.0222` | Honest flaw & fix: v1's 1–3 factor rule throttled strong priors on `H1`; v2's `STRONG_PRIOR_ANCHOR` recovered `+0.0182 R²` (`0.8990→0.9172`), while Bare gained extra data by training on `train+val` via CV. |
| `deepseek-v4.1-flash` | `fmnist` (PyTorch MPS CV, 10k test) | `0.7311` | **`0.9285`** | `0.9157` | — | `-0.0128` | Eidos `InfraError` recovery raised valid run rate **`25% → 62%`**, though v1 baby-step throttle limited peak depth vs Bare's Iter 5 ResNet jump. |
| `deepseek-v4.1-flash` | `house_price` (Ames Tabular ML) | `0.8800` | **`0.9361`** | `0.9042` | — | `-0.0320` | Both arms hit reasoning-token truncation (`valid`: `50%` Bare / `38%` Eidos); v1 baby-step throttle limited Step 1. |

*Note on API-blocked runs:* `deepseek-v4.1-flash` on `blotto` and `prisoners_dilemma` repeatedly exhausted internal `reasoning_tokens` (`finish_reason=length` / `ReadTimeout`) on ChatAnywhere and is recorded honestly in [`adapters/mlgym_autoresearch_results.json`](adapters/mlgym_autoresearch_results.json) without extrapolation.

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

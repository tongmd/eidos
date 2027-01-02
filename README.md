# Eidos

![Eidos](assets/eidos-banner.png)

**A Pure-Rust Scientific Research Workspace, Epistemic Graph Engine, and Strategy-Compression Harness.** Eidos unifies an interactive three-pane research workspace, persistent native CLI coding agents (**Codex**, **Claude Code**, **Antigravity**), hard `0 / 1` claim verification, statistical belief updates, and Minimum Description Length (MDL) strategy compression on a single lock-free `redb` + `ArcSwap` storage engine.

**Hypothesize & Conjecture → Execute & Isolate (`0` Refuted / `1` Established / Statistical Posterior) → Compress Reusable Strategies into the Active Playbook → Steer Coding Agents Across Isolated Git Worktrees**

[Website](https://eidos.stonezhang.com) | [中文文档](README.zh-CN.md)

## Core Capabilities

- **Interactive Three-Pane Research Workspace (`eidos serve --seed-demo`)**:
  - **Left Rail**: Multi-project switcher, instant playable scientific labs, local Git **Connect Repository** wizard (with Day-1 protocol reconnaissance and upstream benchmark templates), isolated `@branch` Git worktrees, and live agent session roster.
  - **Center Stream**: Shared human-and-agent research timeline driving persistent native **Codex** (`codex app-server`), **Claude Code** (`claude --output-format stream-json`), and **Antigravity** (`agy acp`) sessions, inline verification receipts, interactive domain canvases (such as the 54-sticker $3\times 3$ Cube Commutator guided and seeded blinded `g1..g6` lab with non-monotonic valley trajectory scrubbing), and structured `@branch` merge-back (**Adopt Evidence Only** vs **Merge Evidence & Patch**).
  - **Right Rail**: Live epistemic ledger (`0` Refuted claims with microsecond counterexample replay preflight, `1` Established invariants, calibrated posteriors, and `InfraError` fault isolation), **Active Playbook** of MDL-promoted reusable operators automatically injected into every agent turn, **Epistemic Graph** SVG inspector, **Day-1 Protocol Freeze** with 8 adversarial verifier mutation self-checks, bounded **Files & Git Diff** inspector, Overleaf manuscript link, and async arXiv / Semantic Scholar / PubMed literature grounding.
- **Cognitive Strategy Compression (`Active Playbook` & `invoke-strategy`)**: Just as solving a Rubik's Cube relies on discovering invariant-preserving macro sequences (commutators that temporarily dip through unsolved valleys to achieve a net invariant transition) and thereafter thinking in those compressed primitives, Eidos promotes verified positive-MDL operators into an **Active Playbook** callable from the workspace UI, MCP (`invoke_strategy`), and CLI (`eidos invoke-strategy`).
- **Playable Out-of-the-Box Verifiers**:
  - **Cube Commutator Discovery**: Exact 54-sticker permutation group verifier supporting both Guided (`U R F D L B`) and seeded Blinded (`g1..g6`) isomorphism modes; refutes naive `[R, U]` on first-two-layer preservation (`0` + disturbed-cubie counterexample), verifies conjugated `[R U R', D]` (`1`), and promotes `cycle_three_corners(a, b, c)` (+28 bits MDL) to cross the 12-step non-monotonic valley (`17 → 11 → 4 → 10 → 8 → 2 → 0 → 3 → 7 → 2 → 4 → 12 → 20`) in one macro call.
  - **Cross-Building Validation Leakage**: Exposes unseen-group collapse on `Building 117` (`0`), establishes group-disjoint fold isolation (`1`), updates paired 5-seed statistical posteriors (`0.50 → 0.97`), and promotes `group_oof_transform(feature, group_key, folds)`.
  - **Zero-Double-Spend Concurrent Reservations**: Exhaustively model-checks all 24 two-client interleavings to witness TOCTOU double-spend (`0`, Schedule #7) versus atomic single-writer keyed receipts (`1`, `24/24`), promoting `reserve_once(key, units)`.
- **Single-File High-Concurrency Engine (`eidos.redb` + `ArcSwap`)**: Both the append-only BLAKE3 hash-chained ledger and multi-project workspace state share one `redb` database handle (`~/.eidos/eidos.redb`) with lock-free `ArcSwap` multi-reader snapshots, concurrent keyed reservations, idempotent durable receipts, and strict scientific isolation of execution faults (`InfraError` contributes `0.0` log-likelihood and never corrupts scientific posteriors or escape mass).

### Contamination-Free Scientific Discovery Results (Official NewtonBench ICLR 2026 & Blinded 4D Simulators)

![Eidos Contamination-Free Scientific Discovery Results](assets/scientific-results.png)

#### 1. Official NewtonBench (ICLR 2026, `HKUST-KnowComp/NewtonBench`, 12 Counterfactual Shifted Laws across 6 Domains, `noise=1%`, `max_turns=6`)

| Model | Arm | Exact Discovery (`RMSLE <= 0.02`) | Median RMSLE | Mean RMSLE | Avg Experiments |
| --- | --- | ---: | ---: | ---: | ---: |
| `gpt-4o-mini` | Bare (`vanilla_agent`) | `0.0%` (`0/12`) | `4.3382` | `7.1490` | `29.8` |
| `gpt-4o-mini` | **Eidos** | **`58.3%` (`7/12`)** | **`0.0141` (308x lower)** | **`1.3401`** | **`16.0` (-46%)** |
| `gpt-4.1-mini` | Bare (`vanilla_agent`) | `0.0%` (`0/12`) | `3.6415` | `7.6466` | `42.3` |
| `gpt-4.1-mini` | **Eidos** | **`41.7%` (`5/12`)** | **`0.4459` (8.2x lower)** | **`1.2403`** | **`30.0` (-29%)** |
| `claude-sonnet-4-6` | Bare (`vanilla_agent`) | `41.7%` (`5/12`) | `0.0511` | `3.3357` | `44.7` |
| `claude-sonnet-4-6` | **Eidos** | **`75.0%` (`9/12`)** | **`0.00046` (111x lower)** | **`0.2471`** | `46.8` |

#### 2. Blinded 4D Real Numerical Simulators (`agy` / `gemini-4-hydrogen-low`, 12 simulations, 36 unseen 4D OOD tests + real simulator-verified interventions)

| Blinded 4D Simulator (Permuted Channels + Distractor) | Bare OOD RMSE | Eidos OOD RMSE | Bare Interv. Hit / Regret | Eidos Interv. Hit / Regret |
| --- | ---: | ---: | ---: | ---: |
| Sakaguchi–Kuramoto RK4 (64 oscillators, World 1) | `0.1277` (`R²=0.720`) | **`0.1213` (`R²=0.748`, -5.0%)** | `FAIL` / `1.168` | **`PASS` / `0.021` (56x lower)** |
| Sakaguchi–Kuramoto RK4 (64 oscillators, World 2) | `0.1794` (`R²=0.603`) | **`0.1375` (`R²=0.766`, -23.4%)** | `FAIL` / `1.316` | **`PASS` / `0.026` (51x lower)** |
| Stochastic Gene Circuit SDE (`O(400)` mRNA, World 1) | `39.87` (`R²=0.928`) | **`26.11` (`R²=0.969`, -34.5%)** | `PASS` / `0.039` | `PASS` / `0.065` |
| Stochastic Gene Circuit SDE (`O(400)` mRNA, World 2) | `15.90` (`R²=0.987`) | **`12.88` (`R²=0.991`, -19.0%)** | `PASS` / `0.054` | **`PASS` / `0.021` (-61%)** |

### Measured Head-to-Head Results (`agy` / `gemini-4-hydrogen-low`, 27 paired runs, seed 42, budget 4)

| Suite | Metric | Bare | Graph-only | Eidos-full | Key Per-Task Finding |
| --- | --- | ---: | ---: | ---: | --- |
| **BoxingGym** (+ Pyro) | `dugongs` held-out RMSE | 0.2278 | 0.2094 | **0.1480** | **-35.1% RMSE**, better NLL (`-0.014 → -0.075`) |
| **BoxingGym** (+ Pyro) | `location_finding` RMSE | 8.7628 | **1.3414** | 2.1949 | **-75.0% RMSE** (`eidos-full`), **-84.7%** (`graph-only`) |
| **BoxingGym** (+ Pyro) | `peregrines` RMSE | **13.0866** | 87.0840 | 58.7239 | Unscaled `O(1)` priors hurt on `O(100)` count scale (honest failure mode) |
| **DiscoveryBench** | Claim accuracy / Failure isolation | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 100% accuracy & fault isolation across `worldbank`, `archaeology`, `nls_ses` |
| **AI-Feynman / SRBench** | OOD RMSE (3 tasks) | 15.5687 | 15.5682 | **14.0182** | **-10.0% OOD RMSE** & `+0.025` $R^2$ on piecewise phase-shift (`I.14.3-piecewise-regime`) |

### High-Concurrency Stress Verification (`eidos bench-concurrency`, 64 readers / 16 writers)

- **Unified Workspace & Epistemic Graph Engine**: **14.1M+ reads/s** (`0.042 µs` p50, `0.167 µs` p99), concurrent keyed reservations across 64 runs + 192 duplicate idempotency retries + 16 injected `InfraError` faults → **0 lost updates, 0 budget overspend, 0 duplicate settlements, 0 `InfraError` belief corruption**.
- **Ledger Engine**: **86.1M+ reads/s** (`0.042 µs` p50, `0.292 µs` p99), `1,055 writes/s`, `redb` group commits, **complete BLAKE3 hash chain verified on reopen**.

## Quickstart

Install stable Rust (and Python 3 if running external benchmark adapters or `eidos run`).

```sh
unset CC CXX CPPFLAGS LDFLAGS
cargo build --release
./target/release/eidos serve --seed-demo
```

Open `http://127.0.0.1:19520`. Both the workspace projects and epistemic ledger persist in a single `~/.eidos/eidos.redb` file by default. Supply `--db` for an isolated database and `--host` or `--port` to customize the bind address.

```sh
EIDOS_DB="$(mktemp -d)/science.redb"
./target/release/eidos invoke-strategy --db "$EIDOS_DB" --workspace cube-commutator --strategy cycle_three_corners
./target/release/eidos run --db "$EIDOS_DB"
./target/release/eidos status --db "$EIDOS_DB"
./target/release/eidos replay --db "$EIDOS_DB" --at 16 --diff-from 1
./target/release/eidos bench-concurrency
./target/release/eidos bench --episodes 80 --seed 42 --json --output benchmark.json
```

| Command | Purpose |
| --- | --- |
| `serve [--host HOST] [--port PORT] [--db PATH] [--seed-demo]` | Launch the three-pane scientific research workspace, native coding agent multiplexer, REST API, and live SSE stream. |
| `invoke-strategy [--db PATH] --workspace ID --strategy NAME [--args JSON]` | Execute a verified Active Playbook strategy operator directly from scripts or coding agents. |
| `mcp [--db PATH] [--budget N]` | Serve Eidos laboratory and Active Playbook tools over JSON-RPC stdio using the unified `redb` handle. |
| `bench-concurrency` | Stress concurrent `ArcSwap` readers, keyed reservations, idempotency receipts, and `InfraError` isolation, then verify on reopen. |
| `eval-compare` | Run paired `bare` vs `graph-only` vs `eidos-full` evaluations on third-party suites (`--harness agy\|codex\|dsh\|qwen\|zcode\|mock`). |
| `bench [--episodes N] [--seed N] [--json] [--output PATH]` | Run the four paired native regression and ablation suites. |
| `run [--db PATH] [--workdir PATH]` | Execute the phase-transition simulator, verify artifact hashes, commit structural changes, and check replay. |
| `replay --db PATH --at SEQ [--diff-from SEQ]` | Reconstruct a historical state or diff two ledger cursors. |
| `export --db PATH [--format markdown\|json\|dot] [--output PATH]` | Export the head state as Markdown, JSON snapshot, or DOT dependency graph. |
| `status --db PATH` | Inspect head cursor, graph size, observations, and stopping reason. |

## Architecture

```mermaid
flowchart LR
    A["eidos: Three-Pane Workspace, CLI & MCP"] --> B["eidos-runtime: Single redb + ArcSwap, Keyed Reservations, Agent Multiplexer"]
    B --> C["eidos-core & eidos-graph: Scoped Claims (0/1/Posterior), Counterexamples & Reversible Graph Surgery"]
    B --> D["eidos-infer: BOED (EIG + G-VoI), Escape Mass & MDL Strategy Compression"]
    B --> E["Native Coding Agents: Codex, Claude Code, Antigravity (@branch Worktrees)"]
    B --> F["Verifiers, Wasmtime Sandbox, eidos-lit & External Benchmark Oracles"]
```

- **Epistemic State & Fault Isolation (`eidos-core`, `eidos-graph`)**: Content-addressed (BLAKE3) nodes (`Observable`, `Literature`, `Hypothesis`, `Concept`, `Evidence`), deterministic `0` falsification with stored counterexamples for instant preflight rejection, `1` invariant verification, reversible graph surgery (`split_scope`, `coarsen` gated by `AbstractionCertificate`, `invent_latent`), and strict isolation of `InfraError` execution faults.
- **Inference & Strategy Compression (`eidos-infer`)**: Behavioral-family anti-dilution log-posteriors with explicit Open-World Escape Mass $P(M_{\text{open}} \mid D)$, parallel Nested Monte Carlo Expected Information Gain (EIG) + Graph Value of Information (G-VoI), and MDL library extraction that promotes reusable macro strategies only when held-out compression savings exceed definition cost.
- **Unified Runtime & Native Agent Multiplexer (`eidos-runtime`)**: Single `redb` database shared across ledger and project tables, lock-free `ArcSwap` reads, concurrent keyed reservations with durable idempotency receipts, Day-1 repository protocol reconnaissance with 8 adversarial verifier mutation checks, and persistent native **Codex / Claude Code / Antigravity** subprocess sessions with automatic `<eidos_playbook>` injection, proxy routing, secret redaction, and `@branch` Git worktree isolation.
- **Async Literature Grounding (`eidos-lit`)**: Concurrent `reqwest` (`rustls-tls`, zero OpenSSL) queries across arXiv, Semantic Scholar, and PubMed.

## MCP Laboratory & Playbook Server

```sh
./target/release/eidos mcp --db "$EIDOS_DB" --budget 32
```

Configure `eidos mcp` as an MCP stdio server so external coding agents can query experiments, inspect epistemic state, and invoke verified Active Playbook strategies against the shared `redb` database:

| Tool | Example arguments |
| --- | --- |
| `submit_theory` | `{"lang":"expr","source_code":"(if (< x 0) (abs x) (* x 2))"}` |
| `rank_experiments` | `{"candidates":[{"x":2.0},{"action":{"x":3.0},"estimated_cost":2,"noise_model":{"Gaussian":{"sigma":0.5}}}]}` |
| `run_experiment` | `{"action":{"x":2.0},"idempotency_key":"experiment-1"}` |
| `inspect_ledger` | `{"query":"raw_observations","limit":5}` |
| `call_instrument` | `{"instrument":"egg_simplify","payload":{"expression":"(+ x 0)"}}` |
| `invoke_strategy` | `{"workspace_id":"cube-commutator","strategy":"cycle_three_corners","args":{"mode":"guided"}}` |

### Predictor Sandbox ABI

`expr` compiles arithmetic, comparison, Boolean-condition, and piecewise S-expressions to standalone WebAssembly executed inside `wasmtime` (32 KiB I/O cap, 16 MiB linear memory, 1M fuel, epoch deadline, zero imports, canonicalized NaNs). Custom WAT modules export `memory`, `alloc(i32) -> i32`, and `predict(i32, i32) -> i64`, returning MessagePack predictions (`{"point": value}`, `{"gaussian": {"mean": 0.0, "sigma": 1.0}}`, or `{"categorical": {"probs": [[value, probability], ...]}}`).

## External Benchmark Adapters (`adapters/`)

Scientific evaluation should prioritize established, peer-reviewed third-party benchmarks while reserving built-in synthetic suites for fast deterministic regression and ablation checks. Every external oracle in `adapters/` speaks `JsonlSubprocessOracle` over `stdin`/`stdout` — reading `{"version": 1, "id": "<blake3-id>", "action": {...}}` and returning either `{"version": 1, "id": "<blake3-id>", "measurement": {"outcome": ..., "noise_model": ...}}` or `{"version": 1, "id": "<blake3-id>", "error": "..."}` (cleanly isolated as `ExecutionError` without falsifying scientific claims):

- **MLGym** ([`facebookresearch/MLGym`](https://github.com/facebookresearch/MLGym), Meta FAIR + UCSB, arXiv:2502.14499) — [`adapters/mlgym_autoresearch_eval.py`](adapters/mlgym_autoresearch_eval.py) for end-to-end real-code AutoResearch graded against hidden test sets and opponents.
- **NewtonBench** ([`HKUST-KnowComp/NewtonBench`](https://github.com/HKUST-KnowComp/NewtonBench), ICLR 2026) — [`adapters/newtonbench_eval.py`](adapters/newtonbench_eval.py) for counterfactual noisy physical law discovery.
- **BoxingGym** ([`kanishkg/boxing-gym`](https://github.com/kanishkg/boxing-gym), ICLR 2025) — [`adapters/boxinggym_oracle.py`](adapters/boxinggym_oracle.py) across all 10 PyMC generative experimental-design environments (including stateful `--worker` mode).
- **AI-Feynman / SRBench / LLM-SRBench** ([`SJ001/AI-Feynman`](https://github.com/SJ001/AI-Feynman), [`deep-symbolic-mathematics/llm-srbench`](https://github.com/deep-symbolic-mathematics/llm-srbench)) — [`adapters/feynman_srbench_oracle.py`](adapters/feynman_srbench_oracle.py) for symbolic physics equation discovery and piecewise regime shifts.
- **DiscoveryBench** ([`allenai/discoverybench`](https://github.com/allenai/discoverybench), AI2) — [`adapters/discoverybench_oracle.py`](adapters/discoverybench_oracle.py) for real-world CSV data-driven hypothesis discovery.
- **Optional Pyro Grounder** — [`adapters/pyro_grounder.py`](adapters/pyro_grounder.py) for Pyro SVI (`AutoNormal` + `Trace_ELBO`) and Nested Monte Carlo EIG on nonlinear or hierarchical models.

```sh
# Quick adapter smoke test (AI-Feynman / SRBench)
printf '{"version":1,"id":"0000000000000000000000000000000000000000000000000000000000000000","action":{"m":2.0,"g":9.8,"h":3.0}}\n' \
  | python3 adapters/feynman_srbench_oracle.py --equation "m * g * h" --sigma 0.0

# Stateful BoxingGym episode over MCP
./target/release/eidos mcp --db boxinggym.redb --budget 32 --oracle-timeout-secs 120 \
  --oracle-program python3 \
  --oracle-arg adapters/boxinggym_oracle.py --oracle-arg=--worker \
  --oracle-arg=--env --oracle-arg=dugongs --oracle-arg=--seed --oracle-arg=42
```

### Real-Code AutoResearch Evaluation (`facebookresearch/MLGym`, zero test leakage)

Paired budget-matched comparison (**8 real code executions per arm**, hidden test labels & hidden opponents isolated outside the workspace) comparing a keep/revert loop (**Bare**) against **Eidos Epistemic Graph** (branching lineage, closed-form Bayesian Ridge factor attribution, `InfraError` isolation, `m_open` stagnation pivot, comparing single-factor throttling vs prior-anchored branch synthesis) on **`gpt-6-luna`** and **`deepseek-v4.1-flash`**:

![Real-Code MLGym AutoResearch Results](assets/mlgym-autoresearch-results.png)

| Model | Official MLGym Task | Baseline | Bare (8 iters) | Eidos (Factor-Throttled) | Eidos (Prior-Anchored) | Delta (Best Eidos − Bare) | Key Mechanistic Takeaway |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `gpt-6-luna` | `prisoners_dilemma` (Hidden 11-bot) | `2.3743` | `2.4642` | **`2.5826`** | — | **`+0.1183`** (`2.3×` gain) | `m_open=0.92` pivot broke heuristic loop → invented conditional Beta-Binomial opponent belief (`226s` vs `434s`, above MLGym `claude-3.5-sonnet` `2.567`). |
| `gpt-6-luna` | `fmnist` (PyTorch MPS CV, 10k test) | `0.7311` | `0.9155` | **`0.9238`** | — | **`+0.0083`** (`-9.8%` err) | `H3` isolated & refuted random translations; Bare bundled it on Iter 2 and dragged it through Iter 8 (`497s` vs `691s`, above MLGym `gpt-o1` `0.920`). |
| `gpt-6-luna` | `blotto` (Hidden opponent) | `-0.2504` | `0.2515` | `0.2479` | `0.2417` *(ora `0.2508`)* | `-0.0036` | Both converged on the 4-field 30-soldier concentration plateau (~`0.25`, matching MLGym `gpt-o1` `0.248`). |
| `gpt-6-luna` | `house_price` (Ames Tabular ML) | `0.8800` | **`0.9394`** | `0.8990` | `0.9172` *(ora `0.9188`)* | `-0.0222` | Honest flaw & fix: 1–3 factor rule throttled strong priors on `H1`; prior-anchored synthesis recovered `+0.0182 R²` (`0.8990→0.9172`), while Bare gained extra data by training on `train+val` via CV. |
| `deepseek-v4.1-flash` | `fmnist` (PyTorch MPS CV, 10k test) | `0.7311` | **`0.9285`** | `0.9157` | — | `-0.0128` | Eidos `InfraError` recovery raised valid run rate **`25% → 62%`**, though single-factor step throttling limited peak depth vs Bare's Iter 5 ResNet jump. |
| `deepseek-v4.1-flash` | `house_price` (Ames Tabular ML) | `0.8800` | **`0.9361`** | `0.9042` | — | `-0.0320` | Both arms hit reasoning-token truncation (`valid`: `50%` Bare / `38%` Eidos); single-factor throttling limited Step 1. |

*Note on API-blocked runs:* `deepseek-v4.1-flash` on `blotto` and `prisoners_dilemma` repeatedly exhausted internal `reasoning_tokens` (`finish_reason=length` / `ReadTimeout`) and is recorded honestly in [`adapters/mlgym_autoresearch_results.json`](adapters/mlgym_autoresearch_results.json) without extrapolation.

## Built-in Rust Regression & Ablation Suite (`eidos bench`)

Run on macOS arm64 with 80 episodes per suite and seed 42. Episodes share the environment seed across methods.

- **Noisy-BOED.** AUC averages held-out predictive accuracy over the query horizon (tolerance 0.25); ECE uses ten confidence bins.
- **PhaseShift-Physics.** Recovery requires predicting both phases on the independent integer grid; latency counts queries after the first anomaly.
- **CompoLib-Synth.** Exact observations identify each task program from the synthesis grammar; MDL ratio divides raw MDL by compressed library MDL.
- **SpecDisambig.** One-shot rate measures exact rule identification after a single discriminative intervention.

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
cargo test --workspace &&
./target/debug/eidos bench-concurrency
```

Licensed under the [Apache License 2.0](LICENSE).

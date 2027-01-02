# Eidos 格物

![Eidos 格物](assets/eidos-banner.png)

**用纯 Rust 构建的交互式科研工作台、认知图谱引擎与策略压缩系统。** Eidos 将三栏全视口科研工作台、持久原生 Coding Agent 会话（**Codex**、**Claude Code**、**Antigravity**）、硬性 `0 / 1` 命题核验与统计后验更新、以及基于最小描述长度（MDL）的策略压缩统一在单一无锁快照 `redb` + `ArcSwap` 引擎之上。

**提出猜想 → 实验核验与故障隔离（`0` 证伪反例 / `1` 不变量锁定 / 统计后验） → 压缩可复用策略至 Active Playbook → 跨 Git Worktree 驱动 Coding Agent**

[English](README.md) | [项目主页](https://eidos.stonezhang.com)

## 核心能力

- **三栏交互式科研工作台（`eidos serve --seed-demo`）**：
  - **左栏（Projects / Worktrees / Agents）**：多课题工作区切换、开箱即玩的可核验实验室、本地 Git 仓库 **Connect Repository** 接入向导（支持 Day-1 评测协议侦察与第三方基准模板）、`@branch` 隔离 Git Worktree 分支管理，以及活跃 Coding Agent 会话列表。
  - **中栏（Shared Research Stream & Live Lab Canvas）**：人机共享科研对话流，原生持久驱动本机 **Codex**（`codex app-server`）、**Claude Code**（`claude --output-format stream-json`）与 **Antigravity**（`agy acp`）会话；内联展示实验收据与认知状态变化；内置交互式领域画布（如 54 贴纸 $3\times 3$ 魔方换位子实验室，支持 `U R F D L B` 引导态与 `g1..g6` 盲化同构态及非单调谷底轨迹拖动检视）；支持 `@branch` 分支 **仅采纳证据（Adopt Evidence Only）** 或 **合并证据与补丁（Merge Evidence & Patch）**。
  - **右栏（Epistemic Ledger & Active Playbook）**：实时维护 `0` 已证伪命题（附微秒级反例预检拦截重名死胡同）、`1` 已确立不变量、统计后验与 `InfraError` 基础设施故障隔离；展示经 MDL 压缩晋升的 **Active Playbook** 策略算子（每轮自动注入 Coding Agent 上下文）；提供 **Epistemic Graph** 矢量图谱检视、**Day-1 协议冻结**（含 8 项对抗性评测器变异自检）、工作区文件与 Git Diff 浏览、Overleaf 稿件关联以及 arXiv / Semantic Scholar / PubMed 并发文献检索。
- **认知策略压缩（`Active Playbook` 与 `invoke-strategy`）**：如同解魔方时总结出保持前两层不变的换位子宏算子（局部步数虽暂时跌入未还原谷底，但宏尺度上精确置换三个顶角）并在此后用更短的认知原语思考问题，Eidos 将通过核验且具备正 MDL 收益的操作序列晋升入 **Active Playbook**，支持在前端一键执行、通过 MCP `invoke_strategy` 调用或通过命令行 `eidos invoke-strategy` 复用。
- **开箱即玩的纯 Rust 可核验科研案例**：
  - **魔方换位子发现（Cube Commutator Discovery）**：精确模拟 54 贴纸置换群，证伪破坏前两层的朴素 `[R, U]`（标记 `0` 并持久保存受损块反例），核验共轭换位子 `[R U R', D]`（锁定 `1`），晋升 `cycle_three_corners(a, b, c)`（净省 28 bits MDL），单次宏调用跨越 12 步非单调还原谷底（`17 → 11 → 4 → 10 → 8 → 2 → 0 → 3 → 7 → 2 → 4 → 12 → 20`）。
  - **跨建筑验证集泄漏（Cross-Building Validation Leakage）**：捕获 `Building 117` 未见分组塌缩反例（`0`），锁定按分组隔离的折外变换不变量（`1`），更新 5 种子配对统计后验（`0.50 → 0.97`），晋升 `group_oof_transform(feature, group_key, folds)`。
  - **高并发零双花预约（Zero-Double-Spend Concurrent Reservations）**：穷举模型检验双客户端全部 24 种并发交错调度，捕获先读后写双花反例（`0`，Schedule #7），核验单写者键值幂等收据在 `24/24` 调度下零超支（`1`），晋升 `reserve_once(key, units)`。
- **单文件高并发存储引擎（`eidos.redb` + `ArcSwap`）**：BLAKE3 哈希链账本与多课题工作区共享同一个 `~/.eidos/eidos.redb` 数据库实例，读路径采用 `ArcSwap` 无锁多读者快照（实测 **14.1M+ ~ 86.1M+ reads/s**），写路径采用单写者事务、键值并发预约与持久化幂等收据，并严格保证执行异常（`InfraError`）对科学后验零污染。

## 快速开始

安装稳定版 Rust（如需运行外部第三方基准适配器或 `eidos run` 模拟器，需同时安装 Python 3）。

```sh
unset CC CXX CPPFLAGS LDFLAGS
cargo build --release
./target/release/eidos serve --seed-demo
```

浏览器打开 `http://127.0.0.1:19520`。工作区与认知账本默认统一保存在 `~/.eidos/eidos.redb`。可用 `--db` 指定独立数据库路径，用 `--host` 与 `--port` 指定监听地址。

```sh
EIDOS_DB="$(mktemp -d)/science.redb"
./target/release/eidos invoke-strategy --db "$EIDOS_DB" --workspace cube-commutator --strategy cycle_three_corners
./target/release/eidos run --db "$EIDOS_DB"
./target/release/eidos status --db "$EIDOS_DB"
./target/release/eidos replay --db "$EIDOS_DB" --at 16 --diff-from 1
./target/release/eidos bench-concurrency
./target/release/eidos bench --episodes 80 --seed 42 --json --output benchmark.json
```

| 命令 | 用途 |
| --- | --- |
| `serve [--host HOST] [--port PORT] [--db PATH] [--seed-demo]` | 启动三栏交互式科研工作台、原生 Coding Agent 多路复用器、REST API 与 SSE 实时流。 |
| `invoke-strategy [--db PATH] --workspace ID --strategy NAME [--args JSON]` | 在命令行或脚本中直接调用 Active Playbook 中已核验的策略宏算子。 |
| `mcp [--db PATH] [--budget N]` | 通过 JSON-RPC stdio 暴露实验室工具与 `invoke_strategy` 策略调用。 |
| `bench-concurrency` | 运行 64 读线程与多并发键值预约/幂等重试/`InfraError` 注入压测，并在重开库后核验零丢写与零双花。 |
| `eval-compare` | 在外部权威基准上运行配对对照评测（`--harness agy\|codex\|dsh\|qwen\|zcode\|mock`）。 |
| `bench [--episodes N] [--seed N] [--json] [--output PATH]` | 运行四套配对种子的纯 Rust 回归与消融测试集。 |
| `run [--db PATH] [--workdir PATH]` | 执行相变模拟器、核对产物哈希、提交结构修订并核验重放。 |
| `replay --db PATH --at SEQ [--diff-from SEQ]` | 重建历史状态或对比两个账本游标。 |
| `export --db PATH [--format markdown\|json\|dot] [--output PATH]` | 导出当前头部状态的报告、JSON 快照或 DOT 依赖图。 |
| `status --db PATH` | 查看最新游标、图谱规模、观测数和停止原因。 |

## 架构

```mermaid
flowchart LR
    A["eidos: 三栏科研工作台、CLI 与 MCP"] --> B["eidos-runtime: 单一 redb + ArcSwap、并发预约与 Agent 会话管理"]
    B --> C["eidos-core & eidos-graph: 作用域命题 (0/1/后验)、反例预检与可逆图手术"]
    B --> D["eidos-infer: 主动实验设计 (EIG + G-VoI)、开放世界逃逸质量与 MDL 策略压缩"]
    B --> E["原生 Coding Agents: Codex、Claude Code、Antigravity (@branch Worktree)"]
    B --> F["内置核验器、Wasmtime 沙盒、eidos-lit 文献引擎与外部基准适配器"]
```

- **认知状态与故障隔离（`eidos-core`、`eidos-graph`）**：以 BLAKE3 内容寻址组织节点，作用域内确定性反例将命题锁定为 `0` 并支持微秒级反例重放预检，完全核验的不变量锁定为 `1`，执行错误记为 `InfraError` 运行事件且绝不拉低科学假说后验。
- **主动实验与策略压缩（`eidos-infer`）**：并行嵌套蒙特卡洛按期望信息增益（EIG）与图信息价值（G-VoI）排序候选实验，MDL 压缩器仅在留出样本净编码收益为正时将公共动作模式晋升入 Active Playbook。
- **高并发运行时与原生 Agent 协同（`eidos-runtime`）**：单一 `redb` 实例承载账本与工作区表，`ArcSwap` 发布不可变快照；内置 Day-1 仓库协议扫描与 8 项对抗性评测器变异自检；原生对接本机免审批 Coding Agent CLI，自动注入本机 `127.0.0.1:7890` 代理与直连白名单、执行密钥边界脱敏，并在每轮提示词头部注入 `<eidos_playbook>`。

## 外部权威基准适配（`adapters/`）

真正的科研评测优先接入业界成熟的同行评审第三方 Benchmark，内部合成套件仅作确定性回归与消融校验。`adapters/` 目录通过 `JsonlSubprocessOracle` 标准输入输出协议（请求 `{"version": 1, "id": "<blake3-id>", "action": {...}}`，返回 `measurement` 或隔离为执行故障的 `error`）对接以下基准：

- **MLGym**（[`facebookresearch/MLGym`](https://github.com/facebookresearch/MLGym)，Meta FAIR + UCSB，arXiv:2502.14499）— [`adapters/mlgym_autoresearch_eval.py`](adapters/mlgym_autoresearch_eval.py)，真实代码修改与隐藏测试集端到端评测。
- **NewtonBench**（[`HKUST-KnowComp/NewtonBench`](https://github.com/HKUST-KnowComp/NewtonBench)，ICLR 2026）— [`adapters/newtonbench_eval.py`](adapters/newtonbench_eval.py)，反事实含噪物理定律发现评测。
- **BoxingGym**（[`kanishkg/boxing-gym`](https://github.com/kanishkg/boxing-gym)，ICLR 2025）— [`adapters/boxinggym_oracle.py`](adapters/boxinggym_oracle.py)，对接全部 10 个 PyMC 生成式主动实验设计环境（支持 `--worker` 有状态会话模式）。
- **AI-Feynman / SRBench / LLM-SRBench**（[`SJ001/AI-Feynman`](https://github.com/SJ001/AI-Feynman)、[`deep-symbolic-mathematics/llm-srbench`](https://github.com/deep-symbolic-mathematics/llm-srbench)）— [`adapters/feynman_srbench_oracle.py`](adapters/feynman_srbench_oracle.py)，符号物理方程发现与分段相变包装。
- **DiscoveryBench**（[`allenai/discoverybench`](https://github.com/allenai/discoverybench)，AI2）— [`adapters/discoverybench_oracle.py`](adapters/discoverybench_oracle.py)，真实世界 CSV 数据驱动假说检验。
- **可选 Pyro 概率推断器** — [`adapters/pyro_grounder.py`](adapters/pyro_grounder.py)，用于非线性或层次化模型的 Pyro SVI 与嵌套蒙特卡洛 EIG 计算。

## 内置纯 Rust 回归与消融测试集（`eidos bench`）

环境为 macOS arm64，每个套件运行 80 轮，根种子为 42，不同方法共享同一轮环境种子。

- **Noisy-BOED。** AUC 为查询预算内的平均留出预测准确率（容差 0.25），ECE 使用十个置信度分箱。
- **PhaseShift-Physics。** 在独立整数网格上同时恢复两个相位才算成功，恢复延迟统计首次异常后的额外查询步数。
- **CompoLib-Synth。** 从合成语法中精确识别任务程序，MDL 压缩比为原始库描述长度除以提取公共原语后的描述长度。
- **SpecDisambig。** 单步识别率衡量单次高辨识度干预后唯一锁定真实规则的比例。

<!-- BENCH:START -->

### Noisy-BOED

| 方法 | 准确率 AUC | ECE | 平均成本 | 步数 | 步/秒 | 毫秒/步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eidos（完整醒眠） | 0.9616071428571423 | 0.045433727346259084 | 13.4375 | 1075 | 4834.943811139017 | 0.20682763627906978 |
| 随机采样 | 0.8931547619047613 | 0.03370158488147468 | 14.0 | 1120 | 105234.72276053228 | 0.009502566964285714 |
| 仅贝叶斯 | 0.9636904761904755 | 0.04289421311917542 | 13.4875 | 1079 | 4992.523568713592 | 0.2002995050973123 |
| 均匀查询 | 0.9133928571428566 | 0.05039869901514505 | 14.0 | 1120 | 25602.267629418606 | 0.039059040178571425 |

### PhaseShift-Physics

| 方法 | 恢复率 | 恢复延迟 | 步数 | 步/秒 | 毫秒/步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eidos（完整醒眠） | 1.0 | 5.275 | 582 | 25165.844863462968 | 0.0397363969072165 |
| 随机采样 | 0.0 | — | 1040 | 953108.8761929899 | 0.0010491980769230767 |
| 仅贝叶斯 | 0.0 | — | 1040 | 1133463.1003267425 | 0.0008822519230769232 |
| 均匀查询 | 0.9 | 6.180555555555555 | 760 | 47505.19588079947 | 0.02105032894736842 |

### CompoLib-Synth

| 方法 | MDL 压缩比 | 步数 | 步/秒 | 毫秒/步 |
| --- | ---: | ---: | ---: | ---: |
| Eidos（完整醒眠） | 1.6455253901533378 | 480 | 6199.754781615769 | 0.16129670208333333 |
| 随机采样 | 1.0 | 480 | 26115.2248333155 | 0.038291839583333334 |
| 仅贝叶斯 | 1.0 | 480 | 17737.32157501651 | 0.05637829791666667 |
| 均匀查询 | 1.6455253901533378 | 480 | 11746.340134072725 | 0.08513290000000001 |

### SpecDisambig

| 方法 | 单步识别率 | 硬证伪准确率 | 步数 | 步/秒 | 毫秒/步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eidos（完整醒眠） | 1.0 | 1.0 | 80 | 197632.36427597384 | 0.0050599 |
| 随机采样 | 0.0875 | 1.0 | 80 | 245964.64258262873 | 0.004065625000000001 |
| 仅贝叶斯 | 1.0 | 1.0 | 80 | 187225.59748368798 | 0.00534115 |
| 均匀查询 | 0.1125 | 1.0 | 80 | 211198.25972633983 | 0.0047348875 |

<details>
<summary>完整实测 JSON</summary>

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

## 验证

```sh
unset CC CXX CPPFLAGS LDFLAGS &&
cargo fmt --check &&
cargo clippy --all-targets -- -D warnings &&
cargo test --workspace &&
./target/debug/eidos bench-concurrency
```

采用 [Apache License 2.0](LICENSE)。

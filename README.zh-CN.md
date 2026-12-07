# Eidos · 格物

![Eidos · 格物](assets/eidos-banner.png)

**用 Rust 构建的通用自动科研引擎与认知操作系统。** 格物从观测生成具有作用域的可执行假设，选择有辨识力的实验，修订抽象库，并将理论演化写入可回放账本。

**观测 → 抽象 → 提问 → 搜索与重组 → 反馈**

[English](README.md) · [控制台演示](https://eidos.stonezhang.com)

## 快速开始

安装稳定版 Rust 和 Python 3。外部模拟器由 `eidos run` 通过 Python 3 执行。

```sh
unset CC CXX CPPFLAGS LDFLAGS
cargo build --release
./target/release/eidos serve --seed-demo
```

打开 `http://127.0.0.1:19520`。服务默认将账本保存在 `~/.eidos/eidos.redb`。可用 `--db` 指定独立账本，用 `--host` 和 `--port` 更改监听地址。

```sh
EIDOS_DB="$(mktemp -d)/science.redb"
./target/release/eidos run --db "$EIDOS_DB"
./target/release/eidos status --db "$EIDOS_DB"
./target/release/eidos replay --db "$EIDOS_DB" --at 1
./target/release/eidos replay --db "$EIDOS_DB" --at 16 --diff-from 1
./target/release/eidos export --db "$EIDOS_DB" --format dot --output library.dot
./target/release/eidos bench --episodes 80 --seed 42 --json --output benchmark.json
```

| 命令 | 用途 |
| --- | --- |
| `serve [--host HOST] [--port PORT] [--db PATH] [--seed-demo]` | 启动双语控制台、REST API 和 SSE 游标更新。 |
| `bench [--episodes N] [--seed N] [--json] [--output PATH]` | 运行四套使用配对种子的原生基准。指定 `--output` 时将 JSON 写入文件。 |
| `run [--db PATH] [--workdir PATH]` | 执行 Python 3 相变模拟器，核对产物哈希，提交经验证的结构变更，并核验回放。 |
| `replay --db PATH --at SEQ [--diff-from SEQ]` | 重建历史状态，或对比两个账本游标。游标 0 对应空账本。 |
| `export --db PATH [--format markdown\|json\|dot] [--output PATH]` | 导出最新状态的报告、快照或依赖图。 |
| `status --db PATH` | 查看最新游标、图谱规模、观测数和停止原因。 |

## v0.2 MCP 实验室

`eidos mcp --db episode.redb --budget 32` 通过标准输入输出提供五个原子工具，默认运行可重放的有状态测试环境。工具参数、WASM ABI 和 BoxingGym 接入步骤见 [MCP 实验室](README.md#v02-mcp-laboratory)。

`eidos bench-concurrency` 同时运行 64 个快照读线程和 16 个写线程，测量吞吐与延迟，并重新打开账本核对预算、提交结果和 BLAKE3 哈希链。

## 架构

```mermaid
flowchart LR
    A["eidos · 命令行与 Axum 控制台"] --> B["eidos-runtime · Tokio 醒循环、Rayon 眠循环、redb"]
    B --> C["eidos-core · 作用域 DAG 与局部贝叶斯框架"]
    B --> D["Oracle · 命令运行器或版本化 JSONL"]
    B --> E["BLAKE3 产物和可回放账本"]
    D --> F["模拟器、仪器或外部适配器"]
```

- **内核。** 用语法加权最小描述长度构造局部竞争框架先验，每个框架带有显式未解释概率质量。含噪观测在对数空间更新似然。作用域内的确定性反例证伪对应假设。执行错误作为运行事件写入账本。
- **醒循环。** 并行嵌套蒙特卡洛按期望信息增益与成本之比排序。确定性消歧枚举能区分领先假设的干预。声明完整离散域后可判定域内等价。到达信息增益阈值、用尽预算或缺少有辨识力的干预时停止。
- **眠循环。** 记录异常、停滞和 MDL 膨胀的诊断信息。用 `egg` 进行等价饱和，用反合一提取有压缩收益的公共模式，以留出样本验证新的作用域分支。剪枝保留完整账本谱系。
- **运行时。** 有界命令队列将验证通过的操作批量写入 redb，ArcSwap 发布不可变快照。在启动实验前记录尝试。恢复时先将中断尝试记录为执行错误，再发出新问题。

内置求值器执行符号表达式，图谱可保存其他表示以供外部适配器使用。JSONL 适配器每个进程发送一条 `{"version":1,"id":"<问题哈希>","action":{"x":2}}`，并接收同版本同 ID 的 `"measurement":{"outcome":4,"noise_model":"Exact"}` 或 `"error"` 字符串。命令运行器直接发送干预对象并从 stdout 读取测量对象，请求、stdout 和 stderr 均以内容哈希保存。

## 控制台

- **抽象** 查看依赖图、表示、作用域、谱系、支持观测、反例与局部后验。
- **醒眠实验室** 可在四个原生领域之间切换，查看 EIG/成本、观测、触发器和趋势。静态模式播放由 Rust 引擎记录的轨迹，实时模式执行模拟器并写入账本。
- **审计日志** 展开重写前后的表达式、公共原语、验证过的边界与退役节点，支持导出 DOT、Markdown 和 JSON。
- **回放与基准** 对比两个历史游标并查看发布版实测数据。检查历史游标后，图谱和审计日志也会切换到对应状态。

## 外部权威基准适配（`adapters/`）

真正的科研评测应优先改造和接入业界成熟的第三方 Benchmark，而非仅依赖自造合成题。Eidos 通过版本化的 `JsonlSubprocessOracle` v1 协议在 [`adapters/`](adapters/README.md) 提供了三套外部权威基准适配器：

- **BoxingGym**（[`kanishkg/boxing-gym`](https://github.com/kanishkg/boxing-gym)，ICLR 2025）— [`adapters/boxinggym_oracle.py`](adapters/boxinggym_oracle.py)，对接 10 个 PyMC 主动实验设计与理论修订环境。
- **AI-Feynman / SRBench / LLM-SRBench**（[`SJ001/AI-Feynman`](https://github.com/SJ001/AI-Feynman)、[`deep-symbolic-mathematics/llm-srbench`](https://github.com/deep-symbolic-mathematics/llm-srbench)）— [`adapters/feynman_srbench_oracle.py`](adapters/feynman_srbench_oracle.py)，读取上游物理方程 CSV 并支持噪声/相变包装。
- **DiscoveryBench**（[`allenai/discoverybench`](https://github.com/allenai/discoverybench)，AI2）— [`adapters/discoverybench_oracle.py`](adapters/discoverybench_oracle.py)，对接真实世界 CSV 数据驱动假说发现任务。

## 内置纯 Rust 回归与消融测试集（`eidos bench`）

环境为 macOS arm64。每个套件运行 80 轮，根种子为 42。不同方法在同一轮使用相同的环境种子。吞吐量来自各方法的并行批次总耗时，会随机器和负载变化。

- **Noisy-BOED。** AUC 为整个查询预算内的平均留出点预测准确率，绝对误差容许值为 0.25。ECE 使用十个置信度区间。查询成本为实际执行的单位成本查询次数。
- **PhaseShift-Physics。** 在独立整数网格上正确预测两个相位才算恢复。恢复延迟统计成功样本从首次异常到恢复所需的额外查询数。
- **CompoLib-Synth。** 用精确观测从合成语法中识别各任务程序。压缩比为发现后的原始库 MDL 除以最终库 MDL。
- **SpecDisambig。** 单步成功指一次干预后唯一确定真实规则。硬证伪准确率逐项对照真实观测与验证或证伪结果。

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
cargo test &&
cargo build --release
```

采用 MIT 许可证。

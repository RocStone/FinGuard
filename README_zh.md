# FinGuard：面向金融 RAG 的实时幻觉检测与缓解护栏

[English](README.md) | 中文 | [在线交互演示](https://rocstone.github.io/FinGuard/)

基于美国证监会 10-K 财报的金融问答对事实依据要求极高。一旦检索增强生成系统编造百分比、算错平均利润率，或杜撰原文不存在的因果归因，单句错误就会误导下游分析，并沿着同一份简报的上下文继续污染后续句子。

现有幻觉检测器在真实金融助手中面临两个瓶颈。第一，事后核验器必须等待整段回答全部生成完毕才打分，无法在错误到达用户或影响后续句子之前及时拦截。第二，外置判别大模型会额外占用数 GB 显存，并为每轮对话带来显著的交叉编码延迟。

FinGuard 基于 [ProbeTok](https://github.com/pengqian-lu/ProbeTok)，将单个共享探针词元封装为面向 SEC 10-K 财报的实时推理护栏。系统无需部署第二个判别模型，而是在每句结束时直接从冻结生成器的隐藏状态读取幻觉风险。整个过程额外判别模型显存占用为 0 MB，可在生成途中实时标记无依据句子，在毫秒级同时回滚注意力 KV 缓存与循环 Gated-DeltaNet 状态，按需重采样有据可查的替代句子，并通过服务器推送事件流式输出。同一宿主模型还可通过 teacher forcing 逐句核验闭源 LLM 接口返回的回答。

## 两种网页模式：静态演示版与本地自由提问版

FinGuard 将零后端静态展示与本地交互部署拆成两个独立页面，避免访客把预录轨迹与实时推理混淆：

- **公开静态演示版（[docs/index.html](docs/index.html)）**：面向 GitHub Pages 与简历展示，可直接在 [rocstone.github.io/FinGuard](https://rocstone.github.io/FinGuard/) 在线打开，无需显卡或后端。页面通过右侧固定的 Go Next 按钮逐步回放四条经 GPT-6.1-Sol 盲评核验的 Qwen3.5-9B 加 ProbeTok-sel 真实 GPU 轨迹，不设自由提问输入框：
  - Corning FY2021 10-K，拦截将三年平均营业利润率误答为 14.6% 的错误并重生成回准确答案 10.3%，同时清除了杜撰的一次性交易收益归因。
  - Amazon FY2017 10-K，拦截算错的分部营收增速并准确收束在 30.8%。
  - Johnson & Johnson 2023 8-K，在 4 段纯同公司财报切片下替换无原文依据的重组表述。
  - Amcor FY2020 10-K，在 6 段纯同公司财报切片下修正资产负债表陈述。
- **本地实时交互版（`finguard serve`）**：默认挂载在 `http://127.0.0.1:8765/`，分步演示页仍可通过 `GET /demo` 访问。用户可自由输入任何金融问题，在缓解模式与仅检测模式间切换，选择自适应 3 至 10 段检索或固定段数，切换已校准的阈值预设档位或直接填入自定义数值阈值，并实时观看词元流式输出、红绿句级打分与回滚日志。

## FinGuard 相对论文开源代码的增量能力

配套的 [ProbeTok](https://github.com/pengqian-lu/ProbeTok) 仓库提供冻结检测权重与学术基准评测脚本。FinGuard 以只读方式调用该库，并在其上补齐实时金融 RAG 应用所需的六层工程能力：

- **三阶段神经混合检索与自适应 3 至 10 段召回**：[finguard/retriever.py](finguard/retriever.py) 解析两位财年缩写与年份区间，将常见财务比率扩展为标准 GAAP 报表标题，降低封面模板页权重，融合 Okapi BM25、词/字符 TF-IDF 与 BGE 稠密向量（BAAI/bge-base-en-v1.5），默认在 CPU 上用 BAAI/bge-reranker-base 重排前 24 个候选且零额外 GPU 显存，并按相关性动态返回 3 至 10 段原文。
- **金融文本分句与单次解码追踪**：[finguard/splitter.py](finguard/splitter.py) 保留货币小数、Inc. 和 FY2024. 等缩写及内联引用角标，增量追踪句界且避免重复解码整段前缀。
- **内置阈值预设与零标注锚点核验**：[finguard/calibration.py](finguard/calibration.py) 将 RAGTruth 源域预设直接内置进包内，本地用户无需下载任何学术数据集，同时提供 `finguard calibrate` 用文档原话做 teacher forcing 核验，仅当目标文档底噪超过预设时才单向抬高阈值。
- **句界精确缓存回滚与 Best-of-3 缓解**：[finguard/engine.py](finguard/engine.py) 同步保存注意力 KV 缓存、Qwen3.5 Gated-DeltaNet 循环状态与追踪器位置指针，对高风险句最多执行三次温度递增且去重的重采样，全部重试仍越线时保守截停或拒答。
- **线程安全流式服务与外部核验**：[finguard/server.py](finguard/server.py) 基于 Python 标准库实现 HTTP 与服务器推送事件流式服务，并以 `_gpu_lock` 互斥锁串行化 GPU 推理，`finguard verify` 与 `POST /api/verify` 则支持核验闭源 LLM 接口返回的回答。
- **可复用 Python SDK 与批量命令行**：[finguard/sdk.py](finguard/sdk.py) 提供 FinGuardPipeline 封装一次加载、大规模调用的 `ask_batch()`、`verify_batch()` 与 `calibrate_corpus()`，命令行同步提供 `finguard batch-ask` 与 `finguard batch-verify`。

系统框图、校准公式与缓存同步不变量详见 [docs/architecture.md](docs/architecture.md)。

## 实测结果

以下所有数据均直接取自仓库内保存的评测产物，基于公开 FinanceBench SEC 10-K 切片与 HaluBench 金融问答子集，使用冻结的 Qwen3.5-9B ProbeTok-sel 检测器完成，全程未做目标域微调。

### FinanceBench 三阶段检索评测

在来自 32 家公司、中位长度 210 词的 335 个结构化财报切片上，基于 150 条涵盖指标计算、领域判断与新颖问答的真实分析师查询评测。

| 检索器 | Recall@1 | Recall@3 | Recall@5 | Recall@8 | Recall@10 | 全金段命中@10 |
| --- | --- | --- | --- | --- | --- | --- |
| Okapi BM25 | 0.2800 | 0.4600 | 0.5733 | 0.6867 | 0.7400 | 0.6133 |
| 词与字符 TF-IDF | 0.2733 | 0.4200 | 0.6067 | 0.7133 | 0.7400 | 0.6600 |
| 扩展词面混合检索 | 0.4800 | 0.7467 | 0.9000 | 0.9467 | 0.9533 | 0.9133 |
| 神经混合加交叉重排 | **0.6467** | **0.8200** | **0.9067** | **0.9333** | **0.9400** | **0.9200** |

3 至 10 段自适应召回平均每题返回 7.67 段，在全部 150 题上达到 0.9000 任一金段召回率与 0.8733 全部金段覆盖率。

### 零标注阈值校准与精确回滚校验

由 RAGTruth 训练集 2,172 条正例与 12,180 条负例句得到的无参数类别权重先验偏移为 1.724147。在包含 347 条受支持句与 22 条幻觉句的 RAGTruth 验证集 QA 子集上，三档内置预设如下：

| 配置档位 | 源域目标 FPR | 阈值 Logit | 源域 QA TPR | 干净 10-K 锚点 FPR |
| --- | --- | --- | --- | --- |
| `conservative_fpr02` | 2% | 1.325402 | 0.0455 | 0.0% |
| `balanced_fpr05` | 5% | 0.279614 | 0.3636 | 0.0% |
| `strict_fpr10` | 10% | -0.314707 | 0.5455 | 2.0% |

在来自 17 家公司的 100 条干净 10-K 原文锚点句上，得分中位数为 -3.7706，低于源域 QA 受支持句的 -2.8234，因此默认 `balanced_fpr05` 档位无需向上平移。GPU 缓存回滚校验确认与全新前向预填充在绝对容差 0.0 下完全一致，单次回滚耗时 27.6 ms。

### 经 GPT-6.1-Sol 盲评核验的自适应 3 至 10 段端到端缓解效果

在 30 道分层抽样的 FinanceBench 问题上，我们启用自适应 3 至 10 段神经混合重排检索（平均每题 7.43 段，任一金段命中率 0.9667，全部金段命中率 0.9333），成对比较了仅检测基线与 FinGuard 完整回滚缓解方案。所有基线回答、缓解后回答与被拒原句均交由 GPT-6.1-Sol 在 medium 推理强度下严格对照检索原文进行盲评。

| 指标 | 仅检测基线 | FinGuard 缓解 | 变化量 |
| --- | --- | --- | --- |
| 生成总句数 | 153 | 108 | -45 |
| ProbeTok-sel 标记句数 | 53 | 0 | -53 |
| 幻觉句比例，盲评 GPT-6.1-Sol | 0.2418 (37/153) | 0.1296 (14/108) | 绝对 -0.1122，相对 -46.4% |
| 矛盾句与无依据句分布 | 28 与 9 | 11 与 3 | -17 与 -6 |
| 回答级幻觉率，盲评 GPT-6.1-Sol | 0.7000 (21/30) | 0.3333 (10/30) | 绝对 -0.3667，相对 -52.4% |
| 整题准确回答率，盲评 GPT-6.1-Sol | 0.3333 (10/30) | 0.6667 (20/30) | 绝对 +0.3334，翻倍 |
| 单题平均墙钟耗时 | 17.10 s | 18.41 s | +7.6% |
| 额外检测模型显存 | 0 MB | 0 MB | 0 MB |

30 道问题中，FinGuard 共触发 29 次句界回滚，采纳 16 条重生成替代句，并在 13 处持续越线位置保守截停或拒答，全部 30 条输出重复句与残句均为 0。20 道准确回答中含 13 道完整多句回答与 7 道保守截停回答。在 16 组重生成前后对比中，GPT-6.1-Sol 判为幻觉的句子从 9 条降至 5 条，5 条直接由幻觉修正为完全有据，仅 1 条反转。单句独立探测平均耗时 134.74 ms，触发查询的缓存恢复平均耗时 13.96 ms，Qwen3.5-9B 峰值 GPU 分配显存仍为 18.18 GB。

### 已验证的适用边界

- **完整陈述句与孤立数值短语**：在 PatronusAI HaluBench 的 400 条均衡 FinanceBench 子集样本上，标准答案多为 0.25 或 $6.57 这类孤立数值而非完整英文句子，ProbeTok-sel 零样本排序 AUROC 为 0.6971。若将面向陈述句校准的阈值 0.2796 直接套用于孤立数值片段，召回率为 0.9650 而假阳性率升至 0.8850，相比之下完整 10-K 陈述句上的假阳性率为 0.0%。因此 FinGuard 提示词明确要求生成器以完整英文句子作答，以保障固定阈值稳定可靠。
- **延迟与计算核背景**：共享 A100 上使用 PyTorch 回退循环核的独立单句探测平均耗时 134.74 ms。在 ProbeTok 论文的独占 L40 融合双词元步测量中，检测开销约占生成时间的 1.2%。若未安装 flash-linear-attention 与 causal-conv1d，长上下文 Qwen3.5-9B 首段预填充会回退至 PyTorch 实现，耗时明显更长。

## 快速上手

### 安装

检索、内置阈值预设、单元测试与静态演示页均可在纯 CPU 环境下直接运行。如需启用 GPU 实时生成、核验或自定义语料校准，请在 FinGuard 同级目录克隆并安装配套的 [ProbeTok](https://github.com/pengqian-lu/ProbeTok) 仓库（程序会自动探测，也可通过 `PROBETOK_REPO` 指定路径）。

```bash
# 1. 克隆 FinGuard 并安装核心 CPU 依赖
git clone https://github.com/RocStone/FinGuard.git
cd FinGuard
pip install -e .

# 2. 可选：安装 GPU 推理依赖与配套 ProbeTok 仓库
pip install -e ".[gpu]"
git clone https://github.com/pengqian-lu/ProbeTok.git ../ProbeTok
pip install -e ../ProbeTok
```

- **本地模型缓存或离线环境**：将 `HF_HOME` 指向本地 Hugging Face 缓存目录，并在 GPU 命令中追加 `--local-files-only` 以跳过联网查询。
- **可选 Qwen3.5 加速**：按需在 NVIDIA GPU 上安装 flash-linear-attention 与 causal-conv1d 以加速循环预填充，未安装时 Transformers 自动回退至 PyTorch。

### 启动本地实时交互网页

启动 GPU 后端后访问 `http://127.0.0.1:8765/` 即可自由提问、切换检索方式并实时调节阈值。静态分步演示页可通过 `http://127.0.0.1:8765/demo` 访问。

```bash
# 启动完整 GPU 自由提问网页
finguard serve --host 127.0.0.1 --port 8765

# 无 GPU 预览检索与分步演示页
finguard serve --no-gpu --host 127.0.0.1 --port 8765
```

### 命令行与大规模批处理用法

```bash
# 自适应检索 3 至 10 段 SEC 财报切片
finguard retrieve --question "Is 3M a capital-intensive business based on FY2022 data?" --top-k adaptive

# 评测 BM25、TF-IDF、扩展词面、神经重排与自适应召回率
finguard eval-retriever --retriever-device cuda --out data/retriever_benchmark.json

# 在自定义文档库上零标注核验内置阈值预设
finguard calibrate --corpus my_docs.jsonl --out my_calibration.json --n-anchors 100

# 使用预设档位或自定义数值阈值执行单题 GPU 问答
finguard ask --question "Is Boeing's business subject to cyclicality?" --mode mitigate --profile balanced_fpr05

# 面向大规模调用的批量生成与外部回答核验
finguard batch-ask --input questions.jsonl --output guarded_answers.jsonl --profile balanced_fpr05
finguard batch-verify --input llm_outputs.jsonl --output risk_scores.jsonl --threshold 0.28
```

### Python SDK 调用

```python
from finguard import FinGuardPipeline

pipe = FinGuardPipeline.from_pretrained(
    "data/corpus_10k.jsonl",
    profile="balanced_fpr05",
)
answers = pipe.ask_batch(
    ["What is Amazon's revenue growth from FY2016 to FY2017?", "Is Boeing subject to cyclicality?"],
    mode="mitigate",
)
scores = pipe.verify_batch(
    [{"question": "Costco FY2021 total assets?", "response": "Costco reported total assets of $59,268 million."}],
    threshold=0.28,
)
```

### HTTP 与服务器推送事件接口

- `GET /` 返回本地自由提问实时网页。
- `GET /demo` 返回静态分步引导演示页。
- `GET /api/health` 返回 GPU 状态、神经检索开关、语料切片数、已索引公司列表与已校准阈值预设。
- `POST /api/retrieve` 接收 `{"question": "...", "top_k": "adaptive"}` 并返回 3 至 10 段或固定段数切片。
- `POST /api/stream` 接收 `{"question": "...", "mode": "mitigate", "top_k": "adaptive", "threshold": 0.28}` 并推送流式事件。
- `POST /api/verify` 接收 `{"question": "...", "response": "...", "threshold": 0.28}` 并返回外部回答的逐句风险分。

## 测试与规范检查

```bash
pytest -q
python scripts/audit_docs_rules.py
```

## 仓库结构

```text
FinGuard/
  .github/workflows/ci.yml  GitHub Actions CI，运行测试、文档审计与命令行冒烟测试
  finguard/
    splitter.py             金融分句器与增量句界追踪器
    retriever.py            三阶段 BM25、TF-IDF、BGE 向量、重排与自适应 3 至 10 段检索器
    calibration.py          内置阈值预设与干净原文锚点核验器
    engine.py               流式引擎、KV/GDN 回滚与 Best-of-3 重采样
    sdk.py                  FinGuardPipeline 高层批量 Python SDK
    server.py               基于 _gpu_lock 互斥锁的线程安全 HTTP 与 SSE 服务
    cli.py                  retrieve、eval-retriever、calibrate、ask、batch-ask、verify、batch-verify、serve
    static/playground.html  本地实时自由提问网页
  data/                     结构化 10-K 语料、评测问题、干净锚点、校准与检索 JSON
  artifacts/                保存的 HaluBench、端到端缓解与 GPT-6.1-Sol 盲评 JSON
  docs/
    index.html              零外部依赖的静态分步引导演示页
    architecture.md         系统设计、公式推导与 Mermaid 架构图
  scripts/
    build_financebench_data.py  基于 PatronusAI FinanceBench 的 CPU 数据构建脚本
    run_gpt_sol_judge.py        GPT-6.1-Sol (medium) 盲评裁判脚本
    run_gpu_benchmark.py        GPU 校准、HaluBench、端到端与独立裁判评测脚本
    audit_docs_rules.py         Markdown 与 HTML 文档规范自动检查脚本
  tests/                    21 项 CPU 单元、SDK、CLI 与并发回归测试
  README.md                 英文说明文档
  README_zh.md              严格 1 对 1 中文翻译
  LICENSE                   MIT 许可证
```

## 许可协议

本项目基于 [MIT License](LICENSE) 开源。数据集切片源自公开基准 PatronusAI FinanceBench 与 HaluBench。检测器权重与主干模型接口依赖配套的 [ProbeTok](https://github.com/pengqian-lu/ProbeTok) 仓库。

# FinGuard：面向金融 RAG 的实时幻觉检测与缓解护栏

[English](README.md) | 中文

基于美国证监会 10-K 财报的金融问答对事实依据要求极高。一旦检索增强生成系统编造百分比、把单位错写一千倍，或杜撰原文不存在的因果归因，单句错误就会误导下游分析，并沿着同一份简报的上下文继续污染后续句子。

现有幻觉检测器在真实金融助手中面临两个瓶颈。事后核验器必须等待整段回答全部生成完毕才打分，无法在错误到达用户或影响后续句子之前及时拦截。外置判别大模型则会额外占用数 GB 显存，并为每轮对话带来显著的交叉编码延迟。

FinGuard 将 ProbeTok-sel 的单个共享探针词元封装为面向 SEC 10-K 财报的生产级推理护栏。系统无需部署第二个判别模型，而是在每句结束时直接从冻结生成器的隐藏状态读取风险分。整个过程额外判别模型显存占用为 0 MB，可在毫秒级同时回滚注意力 KV 缓存与循环 Gated-DeltaNet 状态，按需重采样有据可查的替代句子，并通过服务器推送事件流式输出。

## 两种网页模式：静态演示版与本地自由提问版

FinGuard 将零后端静态展示与本地真机交互拆成两个独立页面，避免访客把预录动画与实时推理混淆：

- **公开静态演示版（`docs/index.html`）**：面向 GitHub Pages 与简历展示，无需显卡或后端即可打开。页面通过右侧固定的 Go Next 按钮逐步回放四条来自单一公司的真实 Qwen3.5-9B 加 ProbeTok-sel GPU 轨迹，不设自由提问输入框：
  - Corning FY2021 10-K，拦截将利润率误算为 14.7% 从而得出 10.2% 的连锁计算错误，重生成后得到准确标准答案 10.3%。
  - Amazon FY2017 10-K，拦截把 419 亿美元错写成 4190 万美元的千倍单位错误，并最终准确收束在 30.8%。
  - PepsiCo FY2022 10-K，在 6 段同公司财报切片下替换无原文依据的业务归因陈述。
  - American Express FY2022 10-K，在 6 段同公司财报切片下修正表述以贴合原文。
- **本地实时交互版（`finguard serve`）**：默认挂载在 `http://127.0.0.1:8765/`，分步演示页仍可通过 `GET /demo` 访问。用户可自由输入任何问题，在缓解模式与仅检测模式间切换，选择自适应 3 至 6 段检索或固定段数，切换方案 A 阈值预设档位或直接填入自定义阈值，并实时观看词元流式输出、红绿句级打分与回滚日志。

## FinGuard 相对论文开源代码的增量能力

上游 ProbeTok 研究仓库提供冻结检测权重与离线学术基准评测脚本。FinGuard 以只读方式调用该库，并在其上补齐真实金融 RAG 应用所需的六层工程能力：

- **三阶段神经混合检索与自适应多段召回**：`finguard/retriever.py` 解析两位财年缩写与年份区间，将常见财务比率扩展为标准 GAAP 报表标题，降低封面模板页权重，融合 Okapi BM25、词/字符 TF-IDF 与 BGE 稠密向量（`BAAI/bge-base-en-v1.5`），默认在 CPU 上用 `BAAI/bge-reranker-base` 重排前 18 个候选且零额外 GPU 显存，并按相关性动态返回 3 至 6 段原文。
- **金融文本分句与单次解码追踪**：`finguard/splitter.py` 保留货币小数、Inc. 和 FY2024. 等缩写及内联引用角标，增量追踪句界且避免重复解码整段前缀。
- **方案 A 内置阈值预设与锚点核验**：`finguard/calibration.py` 将 RAGTruth 源域标定预设直接内置进包内，本地用户无需下载任何学术数据集，同时提供 `finguard calibrate` 用文档原话做 teacher forcing 核验，仅当目标文档底噪超过预设时才单向抬高阈值。
- **句界精确缓存回滚与 Best-of-3 缓解**：`finguard/engine.py` 同步保存注意力 KV 缓存、Qwen3.5 Gated-DeltaNet 循环状态与追踪器位置指针，对高风险句最多执行三次温度递增且去重的重采样，全部重试仍越线时保守截停或拒答。
- **线程安全流式服务与外部核验**：`finguard/server.py` 基于 Python 标准库实现 HTTP 与服务器推送事件流式服务，并以 `_gpu_lock` 互斥锁串行化 GPU 推理，`finguard verify` 与 `POST /api/verify` 则支持核验闭源 LLM 接口返回的回答。
- **可复用 Python SDK 与批量命令行**：`finguard/sdk.py` 提供 FinGuardPipeline 封装一次加载、大规模调用的 `ask_batch()`、`verify_batch()` 与 `calibrate_corpus()`，命令行同步提供 `finguard batch-ask` 与 `finguard batch-verify`。

系统框图、校准公式与缓存同步不变量详见 [docs/architecture.md](docs/architecture.md)。

## 实测结果

以下所有数据均直接取自仓库内保存的评测产物，基于公开 FinanceBench SEC 10-K 切片与 HaluBench 金融问答子集，使用冻结的 Qwen3.5-9B ProbeTok-sel 检测器完成，全程未做目标域微调。

### FinanceBench 三阶段检索升级评测

在来自 32 家公司、中位长度 210 词的 335 个结构化财报切片上，基于 150 条涵盖指标计算、领域判断与新颖问答的真实分析师查询评测。

| 检索器 | Recall@1 | Recall@3 | Recall@5 | 全金段命中@3 | 全金段命中@5 |
| --- | --- | --- | --- | --- | --- |
| Okapi BM25 | 0.2800 | 0.4600 | 0.5733 | 0.3867 | 0.4600 |
| 词与字符 TF-IDF | 0.2733 | 0.4200 | 0.6067 | 0.3333 | 0.5067 |
| 扩展词面混合检索 | 0.4800 | 0.7467 | 0.9000 | 0.6467 | 0.8200 |
| 神经混合加交叉重排 | **0.6467** | **0.8267** | **0.9267** | **0.7733** | **0.8667** |

3 至 6 段自适应召回平均每题返回 4.39 段，任一金段召回率达到 0.8600，全部金段覆盖率达到 0.8133，较最初固定 3 段词面混合基线的 0.6667 与 0.5800 均大幅提升。

### 方案 A 阈值预设与精确回滚校验

由 RAGTruth 训练集 2,172 条正例与 12,180 条负例句得到的无参数类别权重先验偏移为 1.724147。在包含 347 条受支持句与 22 条幻觉句的 RAGTruth 验证集 QA 子集上，三档内置预设如下：

| 配置档位 | 源域目标 FPR | 阈值 Logit | 源域 QA TPR | 干净 10-K 锚点 FPR |
| --- | --- | --- | --- | --- |
| `conservative_fpr02` | 2% | 1.325402 | 0.0455 | 0.0% |
| `balanced_fpr05` | 5% | 0.279614 | 0.3636 | 0.0% |
| `strict_fpr10` | 10% | -0.314707 | 0.5455 | 2.0% |

在来自 17 家公司的 100 条干净 10-K 原文锚点句上，得分中位数为 -3.7706，低于源域 QA 受支持句的 -2.8234，因此默认 `balanced_fpr05` 档位无需向上平移。GPU 缓存回滚校验确认与全新前向预填充在绝对容差 0.0 下完全一致，单次回滚耗时 27.6 ms。

### 经独立盲评核验的自适应检索端到端缓解效果

在 30 道分层抽样的 FinanceBench 问题上，我们启用自适应神经混合重排检索（平均每题 4.20 段，任一金段命中率 0.8667，全部金段命中率 0.8000），成对比较了仅检测基线与 FinGuard 完整回滚缓解方案，并交由完全独立的外部检测模型 KRLabsOrg Lettuce-Large，即基于 ModernBERT-large 的检测器，在概率阈值 0.50 下进行盲评打分。

| 指标 | 仅检测基线 | FinGuard 缓解 | 变化量 |
| --- | --- | --- | --- |
| 生成总句数 | 157 | 108 | -49 |
| ProbeTok-sel 标记句数 | 54 | 0 | -54 |
| 盲评不支持句比例，Lettuce-Large | 0.3631 | 0.3519 | 绝对 -0.0112，相对 -3.1% |
| 平均风险概率，Lettuce-Large | 0.3715 | 0.3472 | -0.0243 |
| 回答级幻觉率，Lettuce-Large | 0.7000 | 0.7000 | 0.0000 |
| 单题平均墙钟耗时 | 11.69 s | 12.17 s | +4.1% |
| 额外检测模型显存 | 0 MB | 0 MB | 0 MB |

仅将检索从固定 3 段词面混合升级为自适应神经混合重排后，未加缓解的基线不支持句比例便从 0.4150 降至 0.3631，回答级幻觉率从 0.7333 降至 0.7000。开启 FinGuard 缓解后，32 次句界回滚采纳 18 条重生成替代句，并在 14 处持续越线位置保守截停或拒答，全部 30 条输出重复句与残句均为 0。18 条重生成句中有 12 条在独立 Lettuce-Large 盲评下获得严格更低的风险概率。单句独立探测平均耗时 78.09 ms，触发查询的缓存恢复平均耗时 8.52 ms，Qwen3.5-9B 峰值 GPU 分配显存为 18.18 GB。

### 已验证的适用边界

- **完整陈述句与孤立数值短语**：在 PatronusAI HaluBench 的 400 条均衡 FinanceBench 子集样本上，标准答案多为 0.25 或 $6.57 这类孤立数值而非完整英文句子，ProbeTok-sel 零样本排序 AUROC 为 0.6971。若将面向陈述句校准的阈值 0.2796 直接套用于孤立数值片段，召回率为 0.9650 而假阳性率升至 0.8850，相比之下完整 10-K 陈述句上的假阳性率为 0.0%。因此 FinGuard 提示词明确要求生成器以完整英文句子作答，以保障固定阈值稳定可靠。
- **延迟测试硬件背景**：共享 A100 上使用 PyTorch 回退循环核的独立单句探测平均耗时 78.09 ms。在 ProbeTok 论文的独占 L40 融合双词元步测量中，检测开销约占生成时间的 1.2%。

## 快速上手

### 安装

以可编辑模式安装 FinGuard。如需运行 GPU 推理、锚点校准或核验，请将 `PROBETOK_REPO` 指向本地的配套 ProbeTok 代码仓库。检索、内置预设、单元测试与离线交互演示均可在纯 CPU 环境下直接运行。

```bash
pip install -e .
export PROBETOK_REPO=/path/to/ProbeTok-ICLR-2027-Code
export HF_HOME=/path/to/huggingface_cache
```

### 启动本地实时交互网页

启动 GPU 后端后访问 `http://127.0.0.1:8765/` 即可自由提问、切换检索方式并实时调节阈值。静态分步演示页可通过 `http://127.0.0.1:8765/demo` 访问。

```bash
# 启动完整 GPU 自由提问网页
finguard serve --host 127.0.0.1 --port 8765 --local-files-only

# 无 GPU 预览检索与分步演示页
finguard serve --no-gpu --host 127.0.0.1 --port 8765
```

### 命令行与大规模批处理用法

```bash
# 自适应检索 3 至 6 段 SEC 财报切片
finguard retrieve --question "Is 3M a capital-intensive business based on FY2022 data?" --top-k adaptive

# 评测 BM25、TF-IDF、扩展词面、神经重排与自适应召回率
finguard eval-retriever --retriever-device cuda --out data/retriever_benchmark.json

# 在自定义文档库上零标注核验内置方案 A 阈值
finguard calibrate --corpus my_docs.jsonl --out my_calibration.json --n-anchors 100 --local-files-only

# 使用预设档位或自定义阈值执行单题 GPU 问答
finguard ask --question "Is Boeing's business subject to cyclicality?" --mode mitigate --profile balanced_fpr05 --local-files-only

# 面向大规模调用的批量生成与外部回答核验
finguard batch-ask --input questions.jsonl --output guarded_answers.jsonl --profile balanced_fpr05 --local-files-only
finguard batch-verify --input llm_outputs.jsonl --output risk_scores.jsonl --threshold 0.28 --local-files-only
```

### Python SDK 调用

```python
from finguard import FinGuardPipeline

pipe = FinGuardPipeline.from_pretrained(
    "data/corpus_10k.jsonl",
    profile="balanced_fpr05",
    local_files_only=True,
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
- `GET /api/health` 返回 GPU 状态、神经检索开关、语料切片数与方案 A 阈值预设。
- `POST /api/retrieve` 接收 `{"question": "...", "top_k": "adaptive"}` 并返回 3 至 6 段或固定段数切片。
- `POST /api/stream` 接收 `{"question": "...", "mode": "mitigate", "top_k": "adaptive", "threshold": 0.28}` 并推送流式事件。
- `POST /api/verify` 接收 `{"question": "...", "response": "...", "threshold": 0.28}` 并返回外部回答的逐句风险分。

## 测试与规范检查

```bash
python -m unittest discover -s tests -v
python scripts/audit_docs_rules.py
```

## 仓库结构

```text
probetok-finance-guardrail/
  finguard/
    splitter.py             金融分句器与增量句界追踪器
    retriever.py            三阶段 BM25、TF-IDF、BGE 向量、重排与自适应检索器
    calibration.py          方案 A 内置预设与干净原文锚点核验器
    engine.py               流式引擎、KV/GDN 回滚与 Best-of-3 重采样
    sdk.py                  FinGuardPipeline 高层批量 Python SDK
    server.py               基于 _gpu_lock 互斥锁的线程安全 HTTP 与 SSE 服务
    cli.py                  retrieve、eval-retriever、calibrate、ask、batch-ask、verify、batch-verify、serve
    static/playground.html  本地实时自由提问网页
  data/                     结构化 10-K 语料、评测问题、干净锚点、校准与检索 JSON
  artifacts/                保存的 HaluBench、端到端缓解与 Lettuce-Large 盲评 JSON
  docs/
    index.html              零外部依赖的静态分步引导演示页
    architecture.md         系统设计、公式推导与 Mermaid 架构图
  scripts/
    build_financebench_data.py  基于 PatronusAI FinanceBench 的 CPU 数据构建脚本
    run_gpu_benchmark.py        GPU 校准、HaluBench、端到端与独立裁判评测脚本
    audit_docs_rules.py         Markdown 与 HTML 文档规范自动检查脚本
  tests/                    21 项 CPU 单元、SDK、CLI 与并发回归测试
  README.md                 英文说明文档
  README_zh.md              严格 1 对 1 中文翻译
  LICENSE                   MIT 许可证
```

## 许可协议

本项目基于 [MIT License](LICENSE) 开源。数据集切片源自公开基准 PatronusAI FinanceBench 与 HaluBench。检测器权重与主干模型接口依赖配套仓库 ProbeTok-ICLR-2027-Code。

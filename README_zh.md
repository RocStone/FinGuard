# FinGuard：面向金融 RAG 的实时幻觉检测与缓解护栏

[English](README.md) | 中文

基于美国证监会 10-K 财报的金融问答对事实依据要求极高。一旦检索增强生成系统编造百分比、混淆不同财年的数值，或杜撰原文不存在的因果归因，单句错误就会误导下游分析，并沿着同一份简报的上下文继续污染后续句子。

现有幻觉检测器在真实金融助手中面临两个瓶颈。事后核验器必须等待整段回答全部生成完毕才打分，无法在错误到达用户或影响后续句子之前及时拦截。外置判别大模型则会额外占用数 GB 显存，并为每轮对话带来显著的交叉编码延迟。

FinGuard 将 ProbeTok-sel 的单个共享探针词元封装为面向 SEC 10-K 财报的生产级推理护栏。系统无需部署第二个判别模型，而是在每句结束时直接从冻结生成器的隐藏状态读取风险分。整个过程额外判别模型显存占用为 0 MB，可在毫秒级同时回滚注意力 KV 缓存与循环 Gated-DeltaNet 状态，按需重采样有据可查的替代句子，并通过服务器推送事件流式输出。

## 交互式演示

在任意现代浏览器中直接打开 `docs/index.html`，通过 GitHub Pages 静态托管，或运行 `finguard serve --no-gpu` 本地预览即可。页面零外部网络依赖，按线性步骤完整回放四条在 FinanceBench 财报上实测采集的 Qwen3.5-9B 加 ProbeTok-sel GPU 推理轨迹：

- PayPal FY2022 10-K，展示 3 次实时中断与 3 次有依据的句子重生成。
- Boeing FY2022 10-K，纠正将政府合同与航空业周期性风险混淆的陈述。
- Costco FY2021 10-K，将内联推算的小计数字替换为资产负债表原始科目。
- Best Buy FY2019 10-K，修正对已检索文档主题范围的错误概括。

点击右侧固定的 Go Next 按钮即可逐步推进，依次经过用户提问、混合检索、实时检测、核心价值过渡以及实时中断与重生成环节。顶部导航栏支持随时切换案例或完整重播。

## FinGuard 相对论文开源代码的增量能力

上游 ProbeTok 研究仓库提供冻结检测权重与离线学术基准评测脚本。FinGuard 以只读方式调用该库，并在其上补齐真实金融 RAG 应用所需的五层工程能力：

- **混合 SEC 10-K 检索**：`finguard/retriever.py` 通过倒数排名融合将 Okapi BM25 与词二元组及字符 n-gram TF-IDF 结合，并引入有界的公司名、代码别名与财报年份对齐加分。
- **金融文本分句与单次解码追踪**：`finguard/splitter.py` 保留货币小数、Inc. 和 FY2024. 等缩写及内联引用角标，增量追踪句界且避免重复解码整段前缀。
- **两步免标注阈值校准**：`finguard/calibration.py` 基于 RAGTruth 验证集 QA 子集与先验偏移修正计算固定假阳性率阈值，再利用直接从检索财报原文拷贝的 100 条干净事实句在零人工标注成本下校验并单向对齐阈值。
- **句界精确缓存回滚与 Best-of-3 缓解**：`finguard/engine.py` 同步保存注意力 KV 缓存、Qwen3.5 Gated-DeltaNet 循环状态与追踪器位置指针，对高风险句最多执行三次温度递增且去重的重采样，全部重试仍越线时保守截停或拒答。
- **线程安全流式服务与外部核验**：`finguard/server.py` 基于 Python 标准库实现 HTTP 与服务器推送事件流式服务，并以 `_gpu_lock` 互斥锁串行化 GPU 推理，`finguard verify` 与 `POST /api/verify` 则支持核验闭源 LLM 接口返回的回答。

系统框图、校准公式与缓存同步不变量详见 [docs/architecture.md](docs/architecture.md)。

## 实测结果

以下所有数据均直接取自仓库内保存的评测产物，基于公开 FinanceBench SEC 10-K 切片与 HaluBench 金融问答子集，使用冻结的 Qwen3.5-9B ProbeTok-sel 检测器完成，全程未做目标域微调。

### FinanceBench 混合 10-K 检索评测

在来自 32 家公司、中位长度 210 词的 335 个结构化财报切片上，基于 150 条涵盖指标计算、领域判断与新颖问答的真实分析师查询评测。

| 检索器 | Recall@1 | Recall@3 | Recall@5 | 查询数 |
| --- | --- | --- | --- | --- |
| Okapi BM25 | 0.2600 | 0.4267 | 0.5333 | 150 |
| 词与字符 TF-IDF | 0.2800 | 0.4267 | 0.5867 | 150 |
| 带元数据对齐的混合 RRF | **0.4333** | **0.6667** | **0.7933** | 150 |

### 两步免标注校准与精确回滚校验

由 RAGTruth 训练集 2,172 条正例与 12,180 条负例句得到的无参数类别权重先验偏移为 1.724147。在包含 347 条受支持句与 22 条幻觉句的 RAGTruth 验证集 QA 子集上，三档冻结阈值配置如下：

| 配置档位 | 源域目标 FPR | 阈值 Logit | 源域 QA TPR | 干净 10-K 锚点 FPR |
| --- | --- | --- | --- | --- |
| `conservative_fpr02` | 2% | 1.325402 | 0.0455 | 0.0% |
| `balanced_fpr05` | 5% | 0.279614 | 0.3636 | 0.0% |
| `strict_fpr10` | 10% | -0.314707 | 0.5455 | 2.0% |

在来自 17 家公司的 100 条干净 10-K 原文锚点句上，得分中位数为 -3.7706，低于源域 QA 受支持句的 -2.8234，因此默认 `balanced_fpr05` 档位无需向上平移。GPU 缓存回滚校验确认与全新前向预填充在绝对容差 0.0 下完全一致，单次回滚耗时 27.6 ms。

### 经独立盲评核验的端到端缓解效果

在 30 道分层抽样的 FinanceBench 问题上，我们成对比较了仅检测基线与 FinGuard 完整回滚缓解方案，并交由完全独立的外部检测模型 KRLabsOrg Lettuce-Large，即基于 ModernBERT-large 的检测器，在概率阈值 0.50 下进行盲评打分。

| 指标 | 仅检测基线 | FinGuard 缓解 | 变化量 |
| --- | --- | --- | --- |
| 生成总句数 | 147 | 108 | -39 |
| ProbeTok-sel 标记句数 | 39 | 0 | -39 |
| 盲评不支持句比例，Lettuce-Large | 0.4150 | 0.3611 | 绝对 -0.0539，相对 -13.0% |
| 平均风险概率，Lettuce-Large | 0.4049 | 0.3793 | -0.0256 |
| 回答级幻觉率，Lettuce-Large | 0.7333 | 0.7333 | 0.0000 |
| 单题平均墙钟耗时 | 16.63 s | 16.93 s | +1.8% |
| 额外检测模型显存 | 0 MB | 0 MB | 0 MB |

30 道问题中，FinGuard 共触发 23 次句界回滚，采纳 11 条重生成替代句，并在 12 处持续越线位置执行保守截停或拒答。全部 30 条缓解输出均通过自动检查，重复句为 0，句尾未闭合截断片段为 0。11 条重生成句中有 6 条在独立 Lettuce-Large 盲评下获得了严格更低的风险概率。Qwen3.5-9B 峰值 GPU 分配显存为 18.18 GB。

回答级幻觉率在 Lettuce-Large 下保持在 0.7333 未变。这如实反映出两项边界：在 335 切片语料下部分问题仍存在检索缺失，且当外部裁判对数值表述细节持不同判定时，单次保守截停不会重写更早的上下文。

### 已验证的适用边界

- **完整陈述句与孤立数值短语**：在 PatronusAI HaluBench 的 400 条均衡 FinanceBench 子集样本上，标准答案多为 0.25 或 $6.57 这类孤立数值而非完整英文句子，ProbeTok-sel 零样本排序 AUROC 为 0.6971。若将面向陈述句校准的阈值 0.2796 直接套用于孤立数值片段，召回率为 0.9650 而假阳性率升至 0.8850，相比之下完整 10-K 陈述句上的假阳性率为 0.0%。因此固定阈值拦截应仅用于完整陈述句而非单独数字。
- **延迟测试硬件背景**：在共享 A100 上使用 PyTorch 回退循环核时，独立调用单句探测平均耗时 139.60 ms，触发查询的缓存恢复耗时 15.28 ms。在 ProbeTok 论文的独占 L40 融合双词元步测量中，检测开销约占生成时间的 1.2%。

## 快速上手

### 安装

以可编辑模式安装 FinGuard。如需运行 GPU 推理或核验，请将 `PROBETOK_REPO` 指向本地的配套 ProbeTok 代码仓库。检索、校准工具、单元测试与离线交互演示均可在纯 CPU 环境下直接运行。

```bash
pip install -e .
export PROBETOK_REPO=/path/to/ProbeTok-ICLR-2027-Code
export HF_HOME=/path/to/huggingface_cache
```

### 无 GPU 预览交互式演示

```bash
finguard serve --no-gpu --host 127.0.0.1 --port 8765
```

在浏览器打开 `http://127.0.0.1:8765` 即可体验真实轨迹分步演示并调用实时混合检索接口。

### 命令行用法

```bash
# 测试混合 10-K 检索
finguard retrieve --question "How much total assets did Costco have at the end of FY2021?" --top-k 3

# 在 FinanceBench 上对比 BM25、TF-IDF 与混合检索 Recall@K
finguard eval-retriever

# 在 GPU 上流式运行带实时护栏的问答
finguard ask --question "Is Boeing's business subject to cyclicality?" --mode mitigate --local-files-only

# 核验外部或闭源模型生成的回答
finguard verify --question "What drove gross margin change for American Express in FY2022?" --response "The provided excerpts contain only cover page metadata and no gross margin figures." --local-files-only
```

### HTTP 与服务器推送事件接口

运行 `finguard serve --host 127.0.0.1 --port 8765 --local-files-only` 启动实时后端，支持以下接口：

- `GET /api/health` 返回模型加载状态、语料切片数与当前校准档位。
- `POST /api/retrieve` 接收 `{"question": "...", "top_k": 3}` 并返回 Top-K 财报切片。
- `POST /api/stream` 接收 `{"question": "...", "mode": "mitigate", "profile": "balanced_fpr05"}`，按服务器推送事件格式依次输出检索、词元、句级得分、中断、重生成、截停与汇总事件。
- `POST /api/verify` 接收 `{"question": "...", "response": "..."}`，返回外部模型回答的逐句风险分。

## 测试与规范检查

运行覆盖金融分句、混合检索、两步校准、多句追踪器回滚同步、命令行子命令与单卡互斥锁串行化的 CPU 单元测试：

```bash
python -m unittest discover -s tests -v
python scripts/audit_docs_rules.py
```

## 仓库结构

```text
probetok-finance-guardrail/
  finguard/
    splitter.py        金融分句器与增量句界追踪器
    retriever.py       Okapi BM25、词/字符 TF-IDF 与 RRF 混合检索器
    calibration.py     先验偏移与干净 10-K 锚点免标注校准
    engine.py          流式引擎、KV/GDN 回滚与 Best-of-3 重采样
    server.py          基于 _gpu_lock 互斥锁的线程安全 HTTP 与 SSE 服务
    cli.py             retrieve、eval-retriever、ask、verify、serve 命令行入口
  data/                结构化 10-K 语料、评测问题、干净锚点与校准 JSON
  artifacts/           保存的 HaluBench、端到端缓解与 Lettuce-Large 盲评 JSON
  docs/
    index.html         零外部依赖的真实轨迹交互演示页
    architecture.md    系统设计、公式推导与 Mermaid 架构图
  scripts/
    build_financebench_data.py  基于 PatronusAI FinanceBench 的 CPU 数据构建脚本
    run_gpu_benchmark.py        GPU 校准、HaluBench、端到端与独立裁判评测脚本
    audit_docs_rules.py         Markdown 与 HTML 文档规范自动检查脚本
  tests/               16 项 CPU 单元与并发回归测试
  README.md            英文说明文档
  README_zh.md         严格 1 对 1 中文翻译
  LICENSE              MIT 许可证
```

## 许可协议

本项目基于 [MIT License](LICENSE) 开源。数据集切片源自公开基准 PatronusAI FinanceBench 与 HaluBench。检测器权重与主干模型接口依赖配套仓库 ProbeTok-ICLR-2027-Code。

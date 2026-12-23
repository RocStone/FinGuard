# FinGuard: Real-Time Hallucination Guardrail for Financial RAG

English | [中文](README_zh.md) | [Live Interactive Demo](https://rocstone.github.io/FinGuard/)

Financial question answering over US SEC 10-K filings demands strict factual grounding. When a retrieval-augmented generation system cites a fabricated percentage, miscalculates an average margin, or invents an unsupported causal driver, a single bad sentence misleads downstream analysis and compounds across subsequent sentences in the same briefing.

Existing hallucination detectors create two practical bottlenecks for live financial assistants. First, post-hoc verifiers wait until the entire response finishes generating before scoring, which prevents stopping an error before it reaches the user or steers later sentences. Second, separate judge models add gigabytes of extra GPU memory and heavy cross-encoder latency to every turn.

FinGuard builds on [ProbeTok](https://github.com/pengqian-lu/ProbeTok) to turn a single shared probe token into a real-time serving guardrail over SEC 10-K filings. Rather than deploying a second verifier model, FinGuard reads hallucination risk directly from the frozen generator's hidden state as each sentence ends. Zero extra detector model VRAM is required, allowing the system to flag unsupported sentences during generation, roll back both attention KV caches and recurrent Gated-DeltaNet states in milliseconds, resample a grounded replacement, and stream verified prose over Server-Sent Events. The same host model also verifies responses from closed-source LLM APIs sentence by sentence via teacher forcing.

## Two Web Modes: Guided Static Demo vs Local Live Playground

FinGuard separates the zero-backend showcase from interactive deployment so visitors never confuse pre-recorded traces with live inference:

- **Guided Static Demo ([docs/index.html](docs/index.html))**: Designed for GitHub Pages and quick portfolio review, available online at [rocstone.github.io/FinGuard](https://rocstone.github.io/FinGuard/) with zero GPU or server required. It replays four Qwen3.5-9B plus ProbeTok-sel GPU traces verified blindly by GPT-6.1-Sol, advancing step by step with a single right-rail Go Next button and no free-form input box:
  - Corning FY2021 10-K, catching a wrong 14.6% three-year margin claim and regenerating back to the exact gold answer of 10.3% while removing an invented transaction-gain explanation.
  - Amazon FY2017 10-K, intercepting miscalculated segment growth breakdowns and grounding the answer cleanly at 30.8%.
  - Johnson & Johnson 2023 8-K, replacing an unsupported restructuring framing across four single-company filing chunks.
  - Amcor FY2020 10-K, correcting a balance-sheet statement across six single-company filing excerpts.
- **Local Live Playground (`finguard serve`)**: Served at `http://127.0.0.1:8765/` while the guided demo remains available at `GET /demo`. Users can ask any free-form financial question, switch between Mitigate and Detect Only modes, choose Adaptive 3 to 10 chunk retrieval or fixed Top-K, adjust calibrated threshold presets or enter a custom numeric threshold, and watch live token streaming, red or green sentence scoring, and cache rollback logs.

## What FinGuard Adds Beyond the Core Paper Code

The companion [ProbeTok](https://github.com/pengqian-lu/ProbeTok) repository provides frozen detector checkpoints and academic benchmark scripts. FinGuard imports that package read-only and adds six engineering layers needed for a live financial RAG application:

- **Three-stage neural hybrid retrieval with adaptive 3 to 10 chunk selection**: [finguard/retriever.py](finguard/retriever.py) parses 2-digit fiscal years and year ranges, expands common financial ratios to canonical GAAP statement headers, de-boosts cover-page boilerplate, fuses Okapi BM25, word/char TF-IDF, and BGE dense embeddings (BAAI/bge-base-en-v1.5) via Reciprocal Rank Fusion, reranks Top-24 candidates with BAAI/bge-reranker-base on CPU for zero extra GPU VRAM, and dynamically selects 3 to 10 chunks.
- **Financial prose splitting and single-decode tracking**: [finguard/splitter.py](finguard/splitter.py) preserves currency decimals, abbreviations such as Inc. and FY2024., and inline citations while tracking sentence boundaries incrementally without redundant full-prefix decoding.
- **Built-in threshold presets and label-free anchor verification**: [finguard/calibration.py](finguard/calibration.py) ships RAGTruth source presets inside the package so local users need no external benchmark downloads, plus `finguard calibrate` to verify any custom document corpus with verbatim teacher-forced anchors and shift thresholds upward only when domain noise exceeds the preset.
- **Exact sentence-boundary cache rollback and Best-of-3 mitigation**: [finguard/engine.py](finguard/engine.py) snapshots attention KV and Qwen3.5 Gated-DeltaNet recurrent states together with synchronized tracker offsets, resamples flagged sentences up to three times with escalating temperature while rejecting duplicates, and conservatively stops or abstains if every retry remains flagged.
- **Thread-safe streaming server and external verification**: [finguard/server.py](finguard/server.py) provides a zero-dependency standard-library HTTP server with Server-Sent Events streaming serialized by `_gpu_lock`, while `finguard verify` and `POST /api/verify` score answers returned by closed-source LLM APIs.
- **Reusable Python SDK and batch CLI**: [finguard/sdk.py](finguard/sdk.py) exposes FinGuardPipeline for single-load high-throughput calling via `ask_batch()`, `verify_batch()`, and `calibrate_corpus()`, mirrored by `finguard batch-ask` and `finguard batch-verify`.

See [docs/architecture.md](docs/architecture.md) for system diagrams, calibration equations, and cache synchronization invariants.

## Verified Results

All numbers below come directly from saved repository artifacts evaluated on public FinanceBench SEC 10-K excerpts and HaluBench financial QA pairs using the frozen Qwen3.5-9B ProbeTok-sel detector with zero target-domain fine-tuning.

### Three-Stage Retrieval Benchmark on FinanceBench

Evaluated across 150 real analyst queries spanning metrics-generated, domain-relevant, and novel-generated questions over 335 structured filing chunks from 32 companies with median length 210 words.

| Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@8 | Recall@10 | All-Gold@10 |
| --- | --- | --- | --- | --- | --- | --- |
| Okapi BM25 | 0.2800 | 0.4600 | 0.5733 | 0.6867 | 0.7400 | 0.6133 |
| Word and Char TF-IDF | 0.2733 | 0.4200 | 0.6067 | 0.7133 | 0.7400 | 0.6600 |
| Lexical Hybrid with Schema Expansion | 0.4800 | 0.7467 | 0.9000 | 0.9467 | 0.9533 | 0.9133 |
| Neural Hybrid with Reranker | **0.6467** | **0.8200** | **0.9067** | **0.9333** | **0.9400** | **0.9200** |

Adaptive selection between 3 and 10 chunks returns an average of 7.67 chunks per query, achieving 0.9000 any-gold recall and 0.8733 all-gold coverage across all 150 queries.

### Label-Free Threshold Calibration and Exact Rollback Check

From 2,172 positive and 12,180 negative RAGTruth training sentences, the parameter-free class-weight prior shift is 1.724147. On the RAGTruth validation QA split containing 347 supported and 22 hallucinated sentences, the three built-in presets are:

| Profile | Source Target FPR | Threshold Logit | Source QA TPR | Clean 10-K Anchor FPR |
| --- | --- | --- | --- | --- |
| `conservative_fpr02` | 2% | 1.325402 | 0.0455 | 0.0% |
| `balanced_fpr05` | 5% | 0.279614 | 0.3636 | 0.0% |
| `strict_fpr10` | 10% | -0.314707 | 0.5455 | 2.0% |

Across 100 clean verbatim 10-K anchor sentences from 17 companies, the median score is -3.7706 compared with -2.8234 for source QA supported sentences, so zero upward adjustment was required for the default `balanced_fpr05` profile. Exact GPU cache rollback verified bit-for-bit equality against a clean fresh prefill at absolute tolerance 0.0, completing in 27.6 ms.

### End-to-End Adaptive 3 to 10 Mitigation Verified Blindly by GPT-6.1-Sol

We compared unmitigated detect-only generation against full FinGuard rollback and mitigation across 30 stratified FinanceBench questions using Adaptive 3 to 10 neural hybrid retrieval, which averaged 7.43 chunks per query with 0.9667 any-gold hit rate and 0.9333 all-gold hit rate. Every baseline response, mitigated response, and rejected original sentence was evaluated blindly by GPT-6.1-Sol at medium reasoning effort strictly against the retrieved filing excerpts.

| Metric | Baseline Detect-Only | FinGuard Mitigate | Delta |
| --- | --- | --- | --- |
| Sentences generated | 153 | 108 | -45 |
| Sentences flagged by ProbeTok-sel | 53 | 0 | -53 |
| Hallucinated sentence rate, blind GPT-6.1-Sol | 0.2418 (37/153) | 0.1296 (14/108) | -0.1122 abs, -46.4% rel |
| Contradicted vs unsupported sentences | 28 vs 9 | 11 vs 3 | -17 vs -6 |
| Response hallucination rate, blind GPT-6.1-Sol | 0.7000 (21/30) | 0.3333 (10/30) | -0.3667 abs, -52.4% rel |
| Accurate answer rate, blind GPT-6.1-Sol | 0.3333 (10/30) | 0.6667 (20/30) | +0.3334 abs, 2.0x |
| Mean wall-clock latency per query | 17.10 s | 18.41 s | +7.6% |
| Extra detector model VRAM | 0 MB | 0 MB | 0 MB |

Across the 30 queries, FinGuard triggered 29 sentence-boundary rollbacks, accepted 16 regenerated replacements, and conservatively stopped or abstained on 13 unresolved flags, passing automated checks with zero duplicate sentences and zero truncated trailing fragments. Among the 20 accurately answered FinGuard queries, 13 were complete multi-sentence answers and 7 were conservative stops. Comparing the 16 rejected original sentences against their accepted replacements under blind GPT-6.1-Sol, 9 original sentences were hallucinated compared with 5 after regeneration, fixing 5 hallucinations cleanly to supported with only 1 regression. Mean separate-call probe latency was 134.74 ms per sentence, cache rollback averaged 13.96 ms per triggered query, and peak Qwen3.5-9B GPU memory remained 18.18 GB.

### Verified Operating Boundaries

- **Complete sentences versus bare numeric tokens**: On 400 balanced samples from the PatronusAI HaluBench FinanceBench subset, where answers are predominantly isolated numbers such as 0.25 or $6.57 rather than complete English sentences, zero-shot ProbeTok-sel ranking achieves AUROC 0.6971. Applying the sentence-calibrated threshold 0.2796 directly to bare numeric fragments produces recall 0.9650 and false-positive rate 0.8850, compared with 0.0% false-positive rate on complete 10-K prose sentences. FinGuard prompts therefore explicitly instruct the generator to write complete English sentences so fixed thresholds remain reliable.
- **Latency and kernel context**: Separate-call rollback probing uses the PyTorch fallback recurrent kernel on a shared A100 at 134.74 ms per sentence. On an isolated L40 running the fused two-token step from the ProbeTok paper, detection overhead is approximately 1.2% of generation time. Without flash-linear-attention and causal-conv1d installed, long-context Qwen3.5-9B prefill falls back to PyTorch and is noticeably slower.

## Quickstart

### Installation

Retrieval, built-in threshold presets, unit tests, and the static demo work on CPU with no GPU required. For live GPU generation, verification, or corpus calibration, clone and install the companion [ProbeTok](https://github.com/pengqian-lu/ProbeTok) repository next to FinGuard (auto-discovered automatically, or override via `PROBETOK_REPO`).

```bash
# 1. Clone FinGuard and install core CPU dependencies
git clone https://github.com/RocStone/FinGuard.git
cd FinGuard
pip install -e .

# 2. Optional: install GPU inference stack and companion ProbeTok repository
pip install -e ".[gpu]"
git clone https://github.com/pengqian-lu/ProbeTok.git ../ProbeTok
pip install -e ../ProbeTok
```

- **Local model cache or offline hosts**: Set `HF_HOME` to your local Hugging Face cache directory and pass `--local-files-only` to GPU commands to avoid network lookups.
- **Optional Qwen3.5 speedup**: Install flash-linear-attention and causal-conv1d for faster recurrent prefill on NVIDIA GPUs, otherwise Transformers automatically falls back to PyTorch.

### Local Live Web Playground

Launch the local backend with GPU generation enabled to ask free-form questions, switch retrieval modes, and tune thresholds live at `http://127.0.0.1:8765/`. The static step-by-step showcase is served at `http://127.0.0.1:8765/demo`.

```bash
# Full live GPU playground with free-form questions
finguard serve --host 127.0.0.1 --port 8765

# Retrieval-only and guided demo preview with no GPU required
finguard serve --no-gpu --host 127.0.0.1 --port 8765
```

### CLI and Large-Scale Batch Usage

```bash
# Retrieve adaptive 3 to 10 SEC filing chunks
finguard retrieve --question "Is 3M a capital-intensive business based on FY2022 data?" --top-k adaptive

# Benchmark BM25, TF-IDF, Lexical Hybrid, Neural Reranked, and Adaptive Recall@K
finguard eval-retriever --retriever-device cuda --out data/retriever_benchmark.json

# Verify built-in threshold presets on your own document corpus with zero labels
finguard calibrate --corpus my_docs.jsonl --out my_calibration.json --n-anchors 100

# Ask one free-form question on GPU with a preset or custom numeric threshold
finguard ask --question "Is Boeing's business subject to cyclicality?" --mode mitigate --profile balanced_fpr05

# Batch generation and external response verification for large-scale workloads
finguard batch-ask --input questions.jsonl --output guarded_answers.jsonl --profile balanced_fpr05
finguard batch-verify --input llm_outputs.jsonl --output risk_scores.jsonl --threshold 0.28
```

### Python SDK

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

### HTTP and Server-Sent Events API

- `GET /` serves the local live free-question playground.
- `GET /demo` serves the static step-by-step guided demo.
- `GET /api/health` returns GPU status, neural retrieval status, chunk count, indexed companies, and calibrated threshold presets.
- `POST /api/retrieve` accepts `{"question": "...", "top_k": "adaptive"}` and returns 3 to 10 chunks or fixed Top-K.
- `POST /api/stream` accepts `{"question": "...", "mode": "mitigate", "top_k": "adaptive", "threshold": 0.28}` and streams Server-Sent Events frames.
- `POST /api/verify` accepts `{"question": "...", "response": "...", "threshold": 0.28}` and returns sentence-level risk scores.

## Tests and Quality Audit

```bash
pytest -q
python scripts/audit_docs_rules.py
```

## Repository Structure

```text
FinGuard/
  .github/workflows/ci.yml  GitHub Actions CI running tests, doc audit, and CLI smoke test
  finguard/
    splitter.py             Financial prose splitter and incremental tracker
    retriever.py            3-stage BM25, TF-IDF, BGE dense, reranker, adaptive 3-10 retriever
    calibration.py          Built-in threshold presets and clean-anchor verifier
    engine.py               Streaming engine, KV/GDN rollback, Best-of-3 resampling
    sdk.py                  FinGuardPipeline high-level batch Python SDK
    server.py               Thread-safe HTTP and SSE server with _gpu_lock mutex
    cli.py                  retrieve, eval-retriever, calibrate, ask, batch-ask, verify, batch-verify, serve
    static/playground.html  Local live free-question web playground
  data/                     Structured 10-K corpus, queries, clean anchors, calibration and retrieval JSON
  artifacts/                Saved HaluBench, E2E mitigation, and GPT-6.1-Sol blind evaluation JSON
  docs/
    index.html              Standalone zero-dependency guided demo for GitHub Pages
    architecture.md         System design, equations, and Mermaid diagrams
  scripts/
    build_financebench_data.py  CPU dataset builder from PatronusAI FinanceBench
    run_gpt_sol_judge.py        Blind GPT-6.1-Sol (medium) faithfulness judge
    run_gpu_benchmark.py        GPU calibration, HaluBench, E2E, and judge runner
    audit_docs_rules.py         Automated Markdown and HTML quality audit
  tests/                    21 CPU unit, SDK, CLI, and concurrency regression tests
  README.md                 English documentation
  README_zh.md              1-to-1 Chinese translation
  LICENSE                   MIT License
```

## License

Released under the [MIT License](LICENSE). Dataset excerpts derive from the public PatronusAI FinanceBench and HaluBench benchmarks. Detector weights and backbone integration rely on the companion [ProbeTok](https://github.com/pengqian-lu/ProbeTok) repository.

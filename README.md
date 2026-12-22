# FinGuard: Real-Time Hallucination Guardrail for Financial RAG

English | [中文](README_zh.md)

Financial question answering over US SEC 10-K filings demands strict factual grounding. When a retrieval-augmented generation system cites a fabricated percentage, merges figures from different fiscal years, or invents an unsupported causal driver, a single bad sentence misleads downstream analysis and compounds across subsequent sentences in the same briefing.

Existing hallucination detectors create two practical bottlenecks for live financial assistants. Post-hoc verifiers wait until the entire response finishes generating before scoring, which prevents stopping an error before it reaches the user or steers later sentences. Separate judge models add gigabytes of extra GPU memory and heavy cross-encoder latency to every turn.

FinGuard turns the single shared probe token of ProbeTok-sel into a production serving guardrail over SEC 10-K filings. Rather than deploying a second verifier model, FinGuard reads risk directly from the frozen generator's hidden state as each sentence ends. Zero extra detector model VRAM is required, allowing the system to flag unsupported sentences in real time, roll back both attention KV caches and recurrent Gated-DeltaNet states in milliseconds, resample a grounded replacement, and stream verified prose over Server-Sent Events.

## Interactive Demo

Open `docs/index.html` directly in any modern browser, host it via GitHub Pages, or serve it locally with `finguard serve --no-gpu`. The page requires zero external network assets and steps linearly through four real Qwen3.5-9B plus ProbeTok-sel GPU traces captured on FinanceBench filings:

- PayPal FY2022 10-K, featuring three real-time interruptions and three grounded sentence regenerations.
- Boeing FY2022 10-K, fixing a misattributed government-contract versus airline-cyclicality claim.
- Costco FY2021 10-K, replacing an inline derived subtotal with direct balance-sheet line items.
- Best Buy FY2019 10-K, correcting a misstated description of retrieved document topics.

Use the single right-rail Go Next button to advance step by step from user query through hybrid retrieval, live detection, the transition rationale, and real-time interruption with regeneration. Switch cases or replay from the top banner at any time.

## What FinGuard Adds Beyond the Core Paper Code

The upstream ProbeTok research repository provides frozen detector checkpoints and offline academic benchmark scripts. FinGuard imports that package read-only and contributes five engineering layers needed for a real financial RAG application:

- **Hybrid SEC 10-K retrieval**: `finguard/retriever.py` combines Okapi BM25 with word bigram and character n-gram TF-IDF via Reciprocal Rank Fusion plus bounded company, ticker alias, and filing-year alignment.
- **Financial prose splitting and single-decode tracking**: `finguard/splitter.py` preserves currency decimals, abbreviations such as Inc. and FY2024., and inline citations while tracking sentence boundaries incrementally without redundant full-prefix decoding.
- **Two-step label-free threshold calibration**: `finguard/calibration.py` derives fixed-FPR thresholds from the RAGTruth validation QA split with prior-shift correction, then checks and aligns them against 100 verbatim factual sentences copied directly from retrieved 10-K excerpts at zero annotation cost.
- **Exact sentence-boundary cache rollback and Best-of-3 mitigation**: `finguard/engine.py` snapshots attention KV and Qwen3.5 Gated-DeltaNet recurrent states together with synchronized tracker offsets, resamples flagged sentences up to three times with escalating temperature while rejecting duplicates, and conservatively stops or abstains if every retry remains flagged.
- **Thread-safe streaming server and external verification**: `finguard/server.py` provides a zero-dependency standard-library HTTP server with Server-Sent Events streaming serialized by `_gpu_lock`, while `finguard verify` and `POST /api/verify` score answers returned by closed-source LLM APIs.

See [docs/architecture.md](docs/architecture.md) for system diagrams, calibration equations, and cache synchronization invariants.

## Verified Results

All numbers below come directly from saved repository artifacts evaluated on public FinanceBench SEC 10-K excerpts and HaluBench financial QA pairs using the frozen Qwen3.5-9B ProbeTok-sel detector with zero target-domain fine-tuning.

### Hybrid 10-K Retrieval on FinanceBench

Evaluated across 150 real analyst queries spanning metrics-generated, domain-relevant, and novel-generated questions over 335 structured filing chunks from 32 companies with median length 210 words.

| Retriever | Recall@1 | Recall@3 | Recall@5 | Queries |
| --- | --- | --- | --- | --- |
| Okapi BM25 | 0.2600 | 0.4267 | 0.5333 | 150 |
| Word and Char TF-IDF | 0.2800 | 0.4267 | 0.5867 | 150 |
| Hybrid RRF with Metadata Alignment | **0.4333** | **0.6667** | **0.7933** | 150 |

### Two-Step Label-Free Calibration and Exact Rollback Check

From 2,172 positive and 12,180 negative RAGTruth training sentences, the parameter-free class-weight prior shift is 1.724147. On the RAGTruth validation QA split containing 347 supported and 22 hallucinated sentences, the three frozen decision profiles are:

| Profile | Source Target FPR | Threshold Logit | Source QA TPR | Clean 10-K Anchor FPR |
| --- | --- | --- | --- | --- |
| `conservative_fpr02` | 2% | 1.325402 | 0.0455 | 0.0% |
| `balanced_fpr05` | 5% | 0.279614 | 0.3636 | 0.0% |
| `strict_fpr10` | 10% | -0.314707 | 0.5455 | 2.0% |

Across 100 clean verbatim 10-K anchor sentences from 17 companies, the median score is -3.7706 compared with -2.8234 for source QA supported sentences, so zero upward adjustment was required for the default `balanced_fpr05` profile. Exact GPU cache rollback verified bit-for-bit equality against a clean fresh prefill at absolute tolerance 0.0, completing in 27.6 ms.

### End-to-End Mitigation Verified by an Independent Blind Judge

We compared unmitigated detect-only generation against full FinGuard rollback and mitigation across 30 stratified FinanceBench questions, scored blindly by an independent external detector, KRLabsOrg Lettuce-Large based on ModernBERT-large, at probability threshold 0.50.

| Metric | Baseline Detect-Only | FinGuard Mitigate | Delta |
| --- | --- | --- | --- |
| Sentences generated | 147 | 108 | -39 |
| Sentences flagged by ProbeTok-sel | 39 | 0 | -39 |
| Unsupported sentence rate, blind Lettuce-Large | 0.4150 | 0.3611 | -0.0539 abs, -13.0% rel |
| Mean risk probability, blind Lettuce-Large | 0.4049 | 0.3793 | -0.0256 |
| Response hallucination rate, blind Lettuce-Large | 0.7333 | 0.7333 | 0.0000 |
| Mean wall-clock latency per query | 16.63 s | 16.93 s | +1.8% |
| Extra detector model VRAM | 0 MB | 0 MB | 0 MB |

Across the 30 queries, FinGuard triggered 23 sentence-boundary rollbacks, accepted 11 regenerated replacements, and conservatively stopped or abstained on 12 unresolved flags. All 30 mitigated outputs passed automated checks with zero duplicate sentences and zero truncated trailing fragments. Among the 11 regenerated sentences, 6 received strictly lower risk probabilities from Lettuce-Large than the original rejected sentences. Peak GPU memory allocated on Qwen3.5-9B was 18.18 GB.

The response-level hallucination rate under Lettuce-Large remained unchanged at 0.7333. This reflects two real limits: several questions still face retrieval gaps across the 335-chunk corpus, and a single conservative stop does not rewrite earlier context when an external judge disagrees on subtle numeric phrasing.

### Verified Operating Boundaries

- **Prose sentences versus bare numeric tokens**: On 400 balanced samples from the PatronusAI HaluBench FinanceBench subset, where answers are predominantly isolated numbers such as 0.25 or $6.57 rather than complete English sentences, zero-shot ProbeTok-sel ranking achieves AUROC 0.6971. Applying the prose-calibrated threshold 0.2796 directly to bare numeric fragments produces recall 0.9650 and false-positive rate 0.8850, compared with 0.0% false-positive rate on complete 10-K prose sentences. Fixed-threshold gating should therefore be applied to complete prose clauses rather than standalone numeric values.
- **Latency hardware context**: On a shared A100 running the PyTorch fallback recurrent kernel, separate-call sentence checks average 139.60 ms per sentence, with rollback restore taking 15.28 ms per triggered query. In the ProbeTok paper on an isolated L40 running the fused two-token step, detection overhead is approximately 1.2% of generation time.

## Quickstart

### Installation

Install FinGuard in editable mode and point `PROBETOK_REPO` at your local checkout of the companion ProbeTok code repository when running GPU inference or verification. Retrieval, calibration helpers, unit tests, and the offline demo work on CPU with no GPU required.

```bash
pip install -e .
export PROBETOK_REPO=/path/to/ProbeTok-ICLR-2027-Code
export HF_HOME=/path/to/huggingface_cache
```

### Preview the Interactive Demo Without a GPU

```bash
finguard serve --no-gpu --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` in your browser to explore the real-trace interactive walkthrough and query the live hybrid retrieval endpoint.

### CLI Usage

```bash
# Test hybrid 10-K retrieval
finguard retrieve --question "How much total assets did Costco have at the end of FY2021?" --top-k 3

# Benchmark BM25 vs TF-IDF vs Hybrid Recall@K on FinanceBench
finguard eval-retriever

# Stream a real-time guarded answer on GPU
finguard ask --question "Is Boeing's business subject to cyclicality?" --mode mitigate --local-files-only

# Verify an answer produced by an external or closed-source model
finguard verify --question "What drove gross margin change for American Express in FY2022?" --response "The provided excerpts contain only cover page metadata and no gross margin figures." --local-files-only
```

### HTTP and Server-Sent Events API

Start the live backend with `finguard serve --host 127.0.0.1 --port 8765 --local-files-only`. Available endpoints:

- `GET /api/health` returns loaded model status, corpus chunk count, and active calibration profile.
- `POST /api/retrieve` accepts `{"question": "...", "top_k": 3}` and returns Top-K SEC 10-K excerpts.
- `POST /api/stream` accepts `{"question": "...", "mode": "mitigate", "profile": "balanced_fpr05"}` and streams Server-Sent Events frames for retrieval, tokens, sentence scores, interruptions, regenerations, drops, and final summary.
- `POST /api/verify` accepts `{"question": "...", "response": "..."}` and returns sentence-level risk scores for external model outputs.

## Tests and Rule Checks

Run the CPU unit test suite covering financial splitting, hybrid retrieval, two-step calibration, multi-sentence tracker rollback synchronization, CLI subcommands, and single-GPU mutex serialization:

```bash
python -m unittest discover -s tests -v
python scripts/audit_docs_rules.py
```

## Repository Structure

```text
probetok-finance-guardrail/
  finguard/
    splitter.py        Financial prose splitter and incremental tracker
    retriever.py       Okapi BM25, word/char TF-IDF, RRF hybrid retriever
    calibration.py     Prior-shift and clean 10-K anchor calibration
    engine.py          Streaming engine, KV/GDN rollback, Best-of-3 resampling
    server.py          Thread-safe HTTP and SSE server with _gpu_lock mutex
    cli.py             CLI commands for retrieve, eval-retriever, ask, verify, serve
  data/                Structured 10-K corpus, queries, clean anchors, calibration JSON
  artifacts/           Saved HaluBench, E2E mitigation, and Lettuce-Large evaluation JSON
  docs/
    index.html         Standalone zero-dependency interactive real-trace demo
    architecture.md    System design, equations, and Mermaid diagrams
  scripts/
    build_financebench_data.py  CPU dataset builder from PatronusAI FinanceBench
    run_gpu_benchmark.py        GPU calibration, HaluBench, E2E, and judge runner
    audit_docs_rules.py         Automated Markdown and HTML quality audit
  tests/               16 CPU unit and concurrency regression tests
  README.md            English documentation
  README_zh.md         1-to-1 Chinese translation
  LICENSE              MIT License
```

## License

Released under the [MIT License](LICENSE). Dataset excerpts derive from the public PatronusAI FinanceBench and HaluBench benchmarks. Detector weights and backbone integration rely on the companion ProbeTok-ICLR-2027-Code repository.

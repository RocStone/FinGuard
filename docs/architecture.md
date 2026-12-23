# FinGuard Architecture

This document explains how FinGuard wraps the frozen ProbeTok-sel detector around a real financial RAG serving pipeline over US SEC 10-K filings. Every component preserves the upstream ProbeTok detector unchanged while adding domain retrieval, label-free threshold calibration, exact sentence-boundary cache rollback, and thread-safe streaming API orchestration.

## 1. End-to-End Streaming and Rollback Pipeline

FinGuard executes retrieval, autoregressive generation, sentence-level risk probing, and controlled resampling inside a single GPU host model with zero extra detector model VRAM.

```mermaid
flowchart TD
    Q["User Query"] --> QP["Stage 1: Year Parsing, Ratio Expansion, Boilerplate Filter"]
    QP --> R["Stage 2: Tri-Modal RRF (BM25 + TF-IDF + BGE-base)"]
    R --> RR["Stage 3: BGE Reranker and Adaptive 3 to 10 Chunks"]
    RR --> P["Grounded Prompt (Complete-Sentence Instruction)"]
    P --> PF["Single Prompt Prefill (Attention KV + GDN States)"]
    PF --> CK["Save Verified Checkpoint (last_green_ckpt)"]
    CK --> GEN["Autoregressive Token Decode (stream_answer)"]
    GEN --> SPLIT["Incremental Financial Splitter (step_peek)"]
    SPLIT -->|"Boundary Pending"| GEN
    SPLIT -->|"Sentence Confirmed"| PROBE["ProbeTok-sel Risk Score (Zero Extra Model VRAM)"]
    PROBE -->|"Logit Below Threshold"| COMMIT["Emit Green Sentence and Sync Checkpoint"]
    COMMIT -->|"More Tokens"| GEN
    PROBE -->|"Logit At or Above Threshold"| RB["Exact KV and GDN Cache Rollback"]
    RB --> RESAMPLE["Best-of-3 Resampling (Escalating Temperature)"]
    RESAMPLE -->|"Candidate Passes Probe and Deduplication"| ACCEPT["Emit Regenerated Green Sentence"]
    ACCEPT --> COMMIT
    RESAMPLE -->|"All 3 Retries Flagged"| DROP["Conservative Stop or Safe Abstention"]
```

The upstream ProbeTok research repository focuses on academic benchmark evaluation and returns results only after full generation completes. FinGuard adds the serving loop needed for interactive production use:

1. `finguard/splitter.py` provides `split_financial_sentences()` and the incremental sentence tracker for financial prose containing decimals such as $47.5 billion, abbreviations such as Inc. and FY2024., and inline citation markers.
2. `finguard/retriever.py` provides the three-stage neural hybrid retriever with BGE dense embeddings, cross-encoder reranking on CPU, and adaptive 3 to 10 chunk selection.
3. `finguard/calibration.py` ships built-in label-free presets plus `calibrate_corpus_method_a()` to verify thresholds against verbatim corpus anchors with zero labels.
4. `finguard/engine.py` provides `FinGuardEngine.stream_answer()`, emitting typed streaming events (`sentence_scored`, `hallucination_interrupted`, `sentence_regenerated`, `sentence_dropped`, plus token and done signals) as each sentence finishes.
5. `finguard/sdk.py` exposes FinGuardPipeline for single-load batch generation and external verification in Python.
6. `finguard/server.py` wraps retrieval and generation inside a standard-library HTTP server with Server-Sent Events streaming, a local live playground at `/`, a guided demo at `/demo`, and a process-wide GPU mutex (`_gpu_lock`).

## 2. Three-Stage Adaptive Neural Hybrid Retrieval

Financial questions frequently mix exact line-item numbers, 2-digit fiscal years such as FY22, analytical ratios such as quick ratio or gross margin, and multi-statement dependencies that cannot fit cleanly into a fixed 3-chunk cap. `finguard/retriever.py` resolves these in three stages while defaulting to CPU execution so zero extra GPU VRAM is consumed:

1. **Query parsing and boilerplate filtering**: Extracts 4-digit years, 2-digit fiscal years, and year ranges, appends canonical GAAP statement titles for common financial ratios, and penalizes SEC cover-page boilerplate unless the question asks for filing metadata.
2. **Tri-modal Reciprocal Rank Fusion**: Combines Okapi BM25, weighted word/char TF-IDF, and dense BGE embeddings (BAAI/bge-base-en-v1.5, cached locally in `data/.bge_cache_*.npz`) with company, ticker alias, and fiscal-year alignment bonuses:

$$
\text{RRF}(d) = \frac{1}{k + r_{\text{BM25}}(d)} + \frac{1}{k + r_{\text{TF-IDF}}(d)} + \frac{1.25}{k + r_{\text{BGE}}(d)}
$$

3. **Cross-encoder reranking and adaptive Top-K**: Reranks the Top-24 candidates with BAAI/bge-reranker-base and keeps ranks 1 through 3 plus additional chunks up to 10 whenever reranker probability meets 0.025, reaches 0.18 of the top chunk above 0.005, or belongs to the same filing as the top chunk above 0.003, within a 2,600-word prompt budget.

## 3. Two-Step Label-Free Threshold Calibration

ProbeTok-sel is trained with class weighting, which shifts raw output logits upward and prevents using zero as a universal decision boundary. Furthermore, a new enterprise RAG domain typically lacks labeled hallucination examples for threshold tuning. FinGuard solves this with a two-step calibration procedure in `finguard/calibration.py`.

### Step 1: Source-Domain Prior Shift and Fixed-FPR Quantiles

From the source RAGTruth training labels, FinGuard computes the parameter-free class-weight log-odds shift:

$$
s_0 = \log\left(\frac{N_{\text{neg}}}{N_{\text{pos}}}\right)
$$

For any raw sentence logit $$z$$, the prior-adjusted risk probability displayed by the API is:

$$
p_{\text{cal}}(z) = \sigma(z - s_0)
$$

Decision thresholds are then derived directly from negative, supported sentences in the RAGTruth validation QA split using empirical upper quantiles:

- Profile `conservative_fpr02` picks the 98th percentile for a 2% source false-positive rate.
- Profile `balanced_fpr05` picks the 95th percentile as the default 5% source false-positive rate.
- Profile `strict_fpr10` picks the 90th percentile for a 10% source false-positive rate.

### Step 2: Target-Domain Clean Anchor Alignment

To guard against false alarms when moving from open-domain QA to number-dense SEC filings, FinGuard scores 100 verbatim factual sentences extracted directly from retrieved 10-K excerpts. Because those sentences are copied straight from source documents, they serve as guaranteed supported anchors at zero human annotation cost.

Let $$q_p^{\text{src}}$$ be the source threshold at quantile $$p$$ and $$q_p^{\text{anc}}$$ be the matching upper quantile over clean target anchors. The aligned threshold is:

$$
\tau_p = \max\left(q_p^{\text{src}}, \, q_p^{\text{anc}}\right)
$$

This one-sided alignment shifts thresholds upward only when target clean prose scores higher than source clean QA, preventing silent inflation of false alarms while preserving sensitivity when distributions already match.

## 4. Exact KV and Gated-DeltaNet Cache Rollback

Qwen3.5-9B interleaves standard attention layers with hybrid recurrent Gated-DeltaNet layers. Truncating sequence length alone does not restore recurrent hidden states such as `conv_states` and `recurrent_states`. To regenerate a single flagged sentence without re-prefilling the long 10-K prompt, FinGuard relies on exact full-cache snapshots via `backbone.snapshot_cache()` and `backbone.restore_cache()`.

### Tracker and Cache Synchronization Invariant

Incremental sentence boundary confirmation always lags by one peeked token. For example, a period token at index `t_end` cannot be confirmed until the following token arrives to verify the dot is not a decimal point or an abbreviation. Consequently, a raw tracker snapshot captured immediately after committing `t_end` still holds `pos_c` at the start of the sentence that just ended.

FinGuard enforces synchronization via `FinancialSentenceTracker.snapshot_at_sentence()` whenever a verified green sentence updates `last_green_ckpt` or an accepted candidate sentence replaces a red sentence:

1. Both `step_peek()` and `finish()` record `abs_end` alongside `char_end` and `tok_end`.
2. When a sentence passes ProbeTok-sel, `snapshot_at_sentence()` copies the cached state at `t_end`, advances `pos_c` past `abs_end`, and appends the confirmed record into the tracker's confirmed list.
3. A 6-token rolling snapshot buffer bounds host memory during long sentences while allowing exact restoration even if a boundary confirms slightly more than one token late.

### Probe-Gated Best-of-3 Resampling

When a sentence crosses the calibrated threshold, the engine rolls back to `last_green_ckpt` and samples up to 3 replacement candidates using escalating diversity defined in `DEFAULT_RETRY_SCHEDULE`:

- Attempt 1 uses temperature 0.45, top-p 0.90, and repetition penalty 1.06.
- Attempt 2 uses temperature 0.70, top-p 0.90, and repetition penalty 1.08.
- Attempt 3 uses temperature 0.85, top-p 0.92, and repetition penalty 1.10.

A candidate is accepted only if it is non-empty, scores strictly below the active threshold, differs from the rejected sentence, and does not duplicate any previously emitted sentence. If all 3 attempts remain flagged, FinGuard rolls back cleanly and stops at the verified prefix, or emits a conservative abstention notice if no verified sentence has been generated yet. Unpunctuated fragments cut off by `max_new_tokens` without hitting EOS are discarded whenever at least one complete sentence already exists.

## 5. Thread-Safe Streaming Server and Mutex Serialization

ProbeTok's fused kernel hooks and readout-layer truncation temporarily modify runtime attributes on the shared frozen host model during forward passes. Running two requests concurrently against the same model instance risks corrupting layer flags or interleaving KV and GDN buffers.

```mermaid
sequenceDiagram
    participant C1 as Client A
    participant C2 as Client B
    participant HTTP as ThreadingHTTPServer
    participant RET as CPU Hybrid Retriever
    participant LOCK as _gpu_lock Mutex
    participant GPU as FinGuardEngine (Qwen3.5-9B + ProbeTok-sel)

    C1->>HTTP: POST /api/stream
    C2->>HTTP: POST /api/stream
    HTTP->>RET: Retrieve Adaptive 3 to 10 Chunks (Parallel CPU)
    HTTP->>RET: Retrieve Adaptive 3 to 10 Chunks (Parallel CPU)
    HTTP-->>C1: SSE event retrieval
    HTTP-->>C2: SSE event retrieval
    HTTP->>LOCK: Client A acquires _gpu_lock
    LOCK->>GPU: Stream tokens and sentence scores for Client A
    GPU-->>C1: SSE token, sentence_scored, done
    LOCK-->>HTTP: Client A releases _gpu_lock
    HTTP->>LOCK: Client B acquires _gpu_lock
    LOCK->>GPU: Stream tokens and sentence scores for Client B
    GPU-->>C2: SSE token, sentence_scored, done
    LOCK-->>HTTP: Client B releases _gpu_lock
```

Retrieval runs concurrently on CPU so waiting clients immediately receive their retrieved filing excerpts over SSE. GPU generation, rollback, and external response verification serialize cleanly behind `_gpu_lock`, requiring zero modifications to the upstream ProbeTok library and zero extra web-framework dependencies beyond the Python standard library.

## 6. External Response Verification Path

When the generator is a closed-source API rather than the local host model, FinGuard exposes `verify_external_response()` through both `finguard verify` and `POST /api/verify`. The input answer is split using `split_financial_sentences()` and scored in one packed forward pass with readout-layer truncation enabled, returning per-sentence raw logits, prior-adjusted probabilities, and binary flags relative to the calibrated threshold.

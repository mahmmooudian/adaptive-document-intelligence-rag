# Engineering Design Decisions

**Project:** Adaptive Document Intelligence RAG

**Version:** TurboRAG v3.1

**Author:** Amir Mohammad Mahmoudian

**Scope:** Current implementation and architectural trade-offs

---

## 1. Architecture Decision Summary

| ID | Architectural Decision | Status |
|---|---|---|
| ADR-001 | Hybrid dense and sparse retrieval | Implemented |
| ADR-002 | Multilingual sentence embeddings | Implemented |
| ADR-003 | In-memory vector indexing | Implemented |
| ADR-004 | Two-stage retrieval and reranking | Implemented |
| ADR-005 | Min-max score normalization | Implemented |
| ADR-006 | Evidence quality filtering | Implemented |
| ADR-007 | Jaccard-based deduplication | Implemented |
| ADR-008 | Adaptive evidence allocation | Implemented |
| ADR-009 | Context budget management | Implemented |
| ADR-010 | Citation-grounded generation | Implemented |
| ADR-011 | Heuristic confidence estimation | Implemented |
| ADR-012 | External LLM inference | Implemented |
| ADR-013 | Session-level index reuse | Implemented |
| ADR-014 | Modular application architecture | Proposed |

## 2. Architectural Decision Records

### ADR-001: Hybrid Retrieval

**Context**

Dense retrieval can capture semantic relationships but may
underperform on exact identifiers and specialized terminology.

Lexical retrieval preserves exact term matching but may miss
semantically equivalent expressions.

**Decision**

Combine normalized dense similarity and BM25 relevance scores
using weights of 0.65 and 0.35, respectively.

**Alternatives**

- Dense-only retrieval
- BM25-only retrieval
- Reciprocal Rank Fusion
- Learned score fusion

**Consequences**

- Combines semantic and lexical relevance signals.
- Introduces score-normalization requirements.
- Fixed weights may not generalize across document domains.
- Comparative retrieval evaluation remains necessary.

**Source:** `HybridRetriever.search`

### ADR-002: Multilingual Embeddings

**Decision**

Use `paraphrase-multilingual-MiniLM-L12-v2` to produce
normalized document and query embeddings.

**Rationale**

A shared multilingual embedding space supports semantic
retrieval across Persian and English document workflows.

**Trade-offs**

- Compact embedding architecture.
- Local inference without a hosted embedding API.
- Potential loss of domain-specific semantic precision.
- Multilingual retrieval quality requires empirical evaluation.

**Source:** `EmbeddingEngine`

### ADR-003: In-Memory Indexing

**Decision**

Store document vectors in a NumPy matrix and construct
a BM25Okapi corpus index within the application process.

**Alternatives**

- FAISS
- Qdrant
- Chroma
- PostgreSQL with pgvector

**Consequences**

- Minimal infrastructure requirements.
- Straightforward debugging and inspection.
- Exhaustive dense retrieval scales linearly with chunk count.
- Index persistence is not implemented.
- Index reconstruction is required for new document sessions.

**Source:** `HybridRetriever.build_index`

### ADR-004: Two-Stage Ranking

**Decision**

Retrieve up to 20 hybrid candidates and retain up to 10
candidates after cross-encoder reranking.

**Rationale**

Applying joint query-passage inference to a bounded candidate
set avoids cross-encoder evaluation over the entire corpus.

**Consequences**

- Separates candidate retrieval from relevance refinement.
- Introduces additional model inference latency.
- Retrieval-stage misses cannot be recovered by reranking.
- Relevance improvement requires controlled evaluation.

**Source:** `HybridRetriever.search`, `Reranker.rerank`

### ADR-005: Score Normalization

**Decision**

Apply independent min-max normalization to dense and
BM25 scores before weighted fusion.

**Consequences**

- Places both relevance signals on comparable numerical scales.
- Constant score distributions are mapped to zero.
- Normalized scores depend on the current indexed corpus.
- Scores must not be interpreted as calibrated probabilities.

**Source:** `HybridRetriever.normalize`

### ADR-006: Evidence Quality Gate

**Decision**

Remove low-value content before applying relevance thresholds.

Accept remaining evidence when:

- Reranker score is at least -5.0; OR
- Hybrid score is at least 0.25.

**Trade-offs**

- Reduces some irrelevant or low-information passages.
- OR-based acceptance is more permissive than AND-based filtering.
- Lexical heuristics may incorrectly reject relevant passages.
- Thresholds are implementation defaults, not validated optima.

**Source:** `filter_low_quality_evidence`

### ADR-007: Evidence Deduplication

**Decision**

Apply greedy Jaccard-based deduplication to normalized
word sets with a similarity threshold of 0.65.

**Consequences**

- Reduces overlapping evidence.
- Preserves the earlier candidate in ranking order.
- Does not reliably detect semantic paraphrases.
- Pairwise comparisons have quadratic worst-case scaling.

**Source:** `deduplicate_evidence`, `jaccard_similarity`

### ADR-008: Adaptive Evidence Allocation

**Decision**

Classify queries using Persian and English lexical markers
and question length.

| Query Category | Maximum Evidence |
|---|---:|
| Simple | 2 |
| Multi-fact | 3 |
| Standard | 3 |
| Analytical | 4 |

**Rationale**

Different question types may require different amounts
of supporting context.

**Consequences**

- Avoids using one fixed evidence budget for every question.
- Classification introduces minimal computational overhead.
- Keyword heuristics can misclassify ambiguous questions.
- The mechanism does not adapt initial retrieval depth.
- Token savings and answer-quality improvements remain
  empirical hypotheses until measured.

**Source:** `classify_query_complexity`, `select_adaptive_evidence`

### ADR-009: Context Budget Management

**Decision**

Limit selected evidence text to a maximum of 1200 words.

Truncate the final evidence block when necessary.

**Consequences**

- Bounds evidence-text growth.
- Provides predictable word-level context allocation.
- Word count is not equivalent to tokenizer token count.
- Metadata and prompt instructions add further tokens.
- Truncation may remove important supporting information.

**Source:** `build_context`

### ADR-010: Citation-Grounded Generation

**Decision**

Assign explicit source identifiers to selected passages
and instruct the language model to cite factual claims.

Resolve generated citation identifiers against the known
source metadata mapping.

**Consequences**

- Improves evidence traceability.
- Supports filename, page and chunk identification.
- Unknown identifiers are excluded from returned source metadata.
- Citation extraction does not establish semantic entailment.
- Prompt constraints do not guarantee factual correctness.

**Source:** `build_prompt`, `extract_citations`

### ADR-011: Confidence Estimation

**Decision**

Combine hybrid relevance, sigmoid-transformed reranker
score and cited-source coverage.

$$
C=0.45H+0.40\sigma(R+3)+0.15S
$$

| Classification | Score |
|---|---|
| High | C >= 0.70 |
| Medium | 0.45 <= C < 0.70 |
| Low | C < 0.45 |

**Consequences**

- Provides an interpretable diagnostic signal.
- Combines multiple evidence-related indicators.
- Does not measure factual correctness directly.
- Has not undergone statistical calibration.

**Source:** `estimate_confidence`

### ADR-012: External LLM Inference

**Decision**

Use Groq-hosted generation with a configurable model.

Default model: `openai/gpt-oss-20b`.

**Configuration**

- Temperature: 0
- Maximum completion tokens: 500
- Non-streaming response

**Consequences**

- Avoids running a local generative language model.
- Requires network access and an API credential.
- Selected evidence crosses an external trust boundary.
- Availability and latency depend on the provider.
- Temperature zero does not guarantee deterministic output.

**Source:** `GroundedAnswerGenerator.generate`

### ADR-013: Session-Level Index Reuse

**Decision**

Build document embeddings and lexical indexes once per
interactive document session.

Reuse the indexes for subsequent questions.

**Consequences**

- Avoids repeated document indexing for every query.
- Reduces redundant model initialization.
- Document changes require a new processing session.
- Persistent caching across process restarts is absent.

**Source:** `run_pipeline`

### ADR-014: Modular Application Architecture

**Status:** Proposed integration

The repository contains reusable modules under `core/core/`,
shared schemas under `models/`, and a generation abstraction
under `llm/`.

The current executable path remains `demo_turborag.py`.

The modular components require integration and validation
before they can replace the standalone implementation.

No production deployment or completed modular migration
is claimed.

## 3. Runtime Decision Flow

```mermaid
flowchart TD
    Q["User Question"] --> R["Hybrid Retrieval"]
    R --> CE["Cross-Encoder Reranking"]
    CE --> G["Quality Gate"]
    G --> D["Jaccard Deduplication"]
    D --> A["Adaptive Evidence Selection"]
    A --> C{"Usable Context?"}

    C -->|Yes| L["Grounded Groq Generation"]
    C -->|No| E["Insufficient Evidence"]

    L --> V["Citation Resolution"]
    E --> V

    V --> H["Heuristic Confidence"]
    H --> O["Final CLI Response"]

    classDef primary fill:#1e3a8a,stroke:#60a5fa,color:#ffffff
    classDef decision fill:#78350f,stroke:#fbbf24,color:#ffffff
    classDef output fill:#14532d,stroke:#4ade80,color:#ffffff

    class Q,R,CE,G,D,A,L,V,H primary
    class C,E decision
    class O output
```

## 4. Non-Functional Characteristics

| Attribute | Current Implementation | Limitation |
|---|---|---|
| Performance | Bounded reranking and session index reuse | No formal load testing |
| Scalability | In-memory processing | No distributed indexing |
| Reliability | Query-level exception handling | No explicit application-level retry policy |
| Security | Environment-based credentials | No authentication or tenant isolation |
| Explainability | Source metadata and ranking scores | No semantic citation verification |
| Observability | Runtime and token reporting | No production tracing infrastructure |
| Maintainability | Logically separated pipeline components | Standalone runtime implementation |
| Reproducibility | Documented configuration | Dependencies are not version-pinned |

## 5. Engineering Risk Register

| Risk | Potential Impact | Proposed Mitigation |
|---|---|---|
| Fixed hybrid weights | Domain-dependent retrieval quality | Retrieval ablation experiments |
| Heuristic query classification | Incorrect evidence allocation | Labeled query evaluation |
| Low-value text filtering | False rejection of relevant evidence | Precision and recall analysis |
| In-memory indexing | Memory and latency growth | Persistent vector indexing |
| External API dependency | Availability and privacy concerns | Provider abstraction and local alternatives |
| Uncalibrated confidence | Misleading interpretation | Calibration and reliability analysis |
| Unsupported generation | Incorrect factual claims | Claim-level evidence verification |
| Document prompt injection | Manipulated generation behavior | Dedicated security evaluation |
| Unpinned dependencies | Environment inconsistency | Reproducible dependency locking |

## 6. Proposed Evaluation Roadmap

The following evaluations are recommended and are not
claimed as completed experiments:

- Dense-only versus BM25-only retrieval.
- Hybrid fusion weight sensitivity.
- Retrieval Recall@K and MRR.
- Cross-encoder reranking ablation.
- Adaptive versus fixed evidence allocation.
- Citation precision and recall.
- Answer faithfulness evaluation.
- Confidence calibration.
- Latency percentile measurements.
- Memory utilization by corpus size.
- Prompt-injection resistance testing.

## 7. Validation Scope

This document describes architectural decisions inferred from
static inspection of the current implementation.

Engineering rationales are documented as design interpretations,
not as historical records of controlled experiments.

No new benchmark results, security guarantees, or production
readiness claims are introduced.

---

[Return to README](../README.md) |
[System Architecture](architecture.md)

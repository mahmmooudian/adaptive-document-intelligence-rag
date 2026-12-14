# System Architecture

**Project:** Adaptive Document Intelligence RAG
**Version:** TurboRAG v3.1
**Author:** Amir Mohammad Mahmoudian
**Status:** Technical Proof of Concept

## 1. High-Level Architecture

```mermaid
flowchart TD

    subgraph INPUT["Input Layer"]
        DOC["PDF / DOCX / TXT"]
        USER["Interactive CLI"]
    end

    subgraph INGESTION["Document Ingestion"]
        PARSER["Document Parser"]
        CLEANER["Text Normalization"]
        CHUNKER["Page-Aware Chunking"]
        PARSER --> CLEANER --> CHUNKER
    end

    subgraph INDEXING["In-Memory Indexing"]
        EMB["Multilingual Embedding Engine"]
        TOK["Lexical Tokenization"]
        MATRIX[("Dense Embedding Matrix")]
        BM25[("BM25 Index")]
        EMB --> MATRIX
        TOK --> BM25
    end

    subgraph RETRIEVAL["Hybrid Retrieval Engine"]
        DENSE["Dense Vector Similarity"]
        SPARSE["BM25 Relevance"]
        NORM["Min-Max Normalization"]
        FUSION["Weighted Hybrid Fusion"]
        TOPK["Top-20 Candidates"]
        DENSE --> NORM
        SPARSE --> NORM
        NORM --> FUSION --> TOPK
    end

    subgraph EVIDENCE["Adaptive Evidence Engine"]
        RERANK["Cross-Encoder Reranking"]
        TOP10["Top-10 Candidates"]
        GATE["Evidence Quality Gate"]
        DEDUP["Jaccard Deduplication"]
        CLASSIFY["Query Complexity Classification"]
        SELECT["Adaptive Evidence Selection"]
        CONTEXT["Context Builder"]
        RERANK --> TOP10 --> GATE --> DEDUP --> SELECT
        CLASSIFY --> SELECT
        SELECT --> CONTEXT
    end

    subgraph GENERATION["Grounded Generation"]
        CHECK{"Context available?"}
        PROMPT["Evidence-Constrained Prompt"]
        EMPTY["Insufficient Evidence Response"]
        CHECK -->|Yes| PROMPT
        CHECK -->|No| EMPTY
    end

    subgraph EXTERNAL["External Service Boundary"]
        GROQ["Groq LLM API"]
    end

    subgraph OUTPUT["Response and Metrics"]
        CITE["Citation Extraction"]
        CONF["Confidence Estimation"]
        METRIC["Latency and Token Metrics"]
        ANSWER["Final CLI Response"]
        CITE --> CONF
        CONF --> ANSWER
        METRIC --> ANSWER
    end

    DOC --> PARSER
    CHUNKER --> EMB
    CHUNKER --> TOK
    MATRIX --> DENSE
    BM25 --> SPARSE
    USER --> DENSE
    USER --> SPARSE
    USER --> RERANK
    USER --> CLASSIFY
    USER --> PROMPT
    TOPK --> RERANK
    CONTEXT --> CHECK
    CONTEXT --> CITE
    PROMPT --> GROQ
    GROQ --> CITE
    GROQ --> METRIC
    EMPTY --> CITE
    SELECT --> CONF

    classDef input fill:#334155,stroke:#94a3b8,color:#ffffff
    classDef ingestion fill:#1e3a8a,stroke:#60a5fa,color:#ffffff
    classDef retrieval fill:#164e63,stroke:#22d3ee,color:#ffffff
    classDef evidence fill:#4c1d95,stroke:#a78bfa,color:#ffffff
    classDef generation fill:#78350f,stroke:#fbbf24,color:#ffffff
    classDef output fill:#14532d,stroke:#4ade80,color:#ffffff

    class DOC,USER input
    class PARSER,CLEANER,CHUNKER ingestion
    class EMB,TOK,MATRIX,BM25,DENSE,SPARSE,NORM,FUSION,TOPK retrieval
    class RERANK,TOP10,GATE,DEDUP,CLASSIFY,SELECT,CONTEXT evidence
    class CHECK,PROMPT,GROQ,EMPTY generation
    class CITE,CONF,METRIC,ANSWER output
```

## 2. Architecture Overview

The system implements a multi-stage Retrieval-Augmented Generation
pipeline combining semantic retrieval, lexical retrieval,
cross-encoder reranking, adaptive evidence selection, and grounded
language model generation.

The executable architecture resides in `demo_turborag.py`.

The layers represent logical responsibilities within a single-process
Python application, not independently deployed microservices.

## 3. Low-Level Architecture

```mermaid
flowchart TD
    MAIN["run_pipeline"]
    MAIN --> PARSE["parse_document"]
    PARSE --> CHUNK["create_document_chunks"]
    CHUNK --> INDEX["HybridRetriever.build_index"]

    INDEX --> EMB["EmbeddingEngine.encode_texts"]
    INDEX --> BM["BM25Okapi"]

    MAIN --> SEARCH["HybridRetriever.search"]
    SEARCH --> RERANK["Reranker.rerank"]
    RERANK --> FILTER["filter_low_quality_evidence"]
    FILTER --> DEDUP["deduplicate_evidence"]
    DEDUP --> SELECT["select_adaptive_evidence"]
    SELECT --> CLASS["classify_query_complexity"]
    SELECT --> CTX["build_context"]
    CTX --> GEN["GroundedAnswerGenerator.generate"]
    GEN --> CANON["canonicalize_citation_brackets"]
    CANON --> CITE["extract_citations"]
    CITE --> CONF["estimate_confidence"]
    CONF --> PRINT["print_final_answer"]
```

## 4. Sequence Diagram

```mermaid
sequenceDiagram
    actor U as User
    participant CLI as Orchestrator
    participant R as Hybrid Retriever
    participant CE as Cross Encoder
    participant E as Evidence Engine
    participant C as Context Builder
    participant G as Groq API

    U->>CLI: Submit document
    CLI->>CLI: Parse and chunk document
    CLI->>R: Build in-memory indexes

    loop Interactive Questions
        U->>CLI: Submit question
        CLI->>R: Hybrid search
        R-->>CLI: Up to 20 candidates
        CLI->>CE: Rerank candidates
        CE-->>CLI: Up to 10 candidates
        CLI->>E: Quality filtering
        E->>E: Jaccard deduplication
        E->>E: Classify query complexity
        E-->>CLI: Up to 2-4 evidence chunks
        CLI->>C: Construct grounded context
        C-->>CLI: Context and source mapping

        alt Context available
            CLI->>G: Generate grounded answer
            G-->>CLI: Answer and token usage
        else Empty context
            CLI->>CLI: Return insufficient evidence
        end

        CLI->>CLI: Extract citations
        CLI->>CLI: Estimate confidence
        CLI-->>U: Answer, citations and metrics
    end
```

## 5. Component Responsibilities

| Component | Responsibility |
|---|---|
| Document Parser | PDF, DOCX and TXT extraction |
| Text Cleaner | Persian character and whitespace normalization |
| Chunker | Document segmentation and source metadata |
| Embedding Engine | Normalized multilingual vectors |
| Hybrid Retriever | Dense and BM25 relevance scoring |
| Cross Encoder | Query-passage relevance estimation |
| Quality Gate | Low-value evidence filtering |
| Deduplication | Jaccard-based redundancy removal |
| Adaptive Selector | Query-dependent evidence allocation |
| Context Builder | Context formatting and provenance |
| Grounded Generator | Groq-hosted inference |
| Citation Processor | Known source identifier extraction |
| Confidence Estimator | Heuristic confidence calculation |

## 6. Model Configuration

| Parameter | Default |
|---|---|
| Embedding model | paraphrase-multilingual-MiniLM-L12-v2 |
| Reranker model | mmarco-mMiniLMv2-L12-H384-v1 |
| LLM model | openai/gpt-oss-20b |
| Dense retrieval weight | 0.65 |
| BM25 weight | 0.35 |
| Retrieval Top-K | 20 |
| Reranking Top-K | 10 |
| Target chunk size | 180 words |
| Maximum chunk size | 260 words |
| Chunk overlap | 40 words |
| Context budget | 1200 words |
| Minimum reranker score | -5.0 |
| Minimum hybrid score | 0.25 |
| Deduplication threshold | 0.65 |
| Temperature | 0 |
| Maximum completion tokens | 500 |

These are implementation defaults, not globally optimized values.

## 7. Mathematical Foundations

### Dense Similarity

$$
s(q,c_i)=\frac{q^T c_i}{\|q\|\|c_i\|}
$$

Normalized vectors allow cosine similarity to be calculated
using NumPy dot products.

### Min-Max Normalization

$$
\hat{s}_i=\frac{s_i-s_{min}}{s_{max}-s_{min}}
$$

Constant score arrays are mapped to zero.

### Hybrid Score Fusion

$$
H_i=0.65\hat{s}_{dense,i}+0.35\hat{s}_{BM25,i}
$$

### Quality Gate

$$
R_i \geq -5.0 \lor H_i \geq 0.25
$$

Low-value text is rejected before score-based filtering.

### Jaccard Similarity

$$
J(A,B)=\frac{|A\cap B|}{|A\cup B|}
$$

Evidence is discarded when similarity to previously retained
evidence is greater than or equal to 0.65.

### Confidence Estimation

$$
C=0.45H+0.40\sigma(R+3)+0.15S
$$

H is the clipped top evidence hybrid score, R is its reranker
score, and S is the cited-source to selected-evidence ratio.

The confidence value is heuristic, not a calibrated probability.

## 8. Adaptive Evidence Selection

```mermaid
flowchart TD
    Q["User Question"] --> A{"Analytical keyword?"}
    A -->|Yes| ANALYTICAL["Analytical: Maximum 4"]
    A -->|No| B{"Connector keyword?"}
    B -->|Yes| MULTI["Multi-Fact: Maximum 3"]
    B -->|No| C{"12 words or fewer?"}
    C -->|Yes| SIMPLE["Simple: Maximum 2"]
    C -->|No| STANDARD["Standard: Maximum 3"]

    ANALYTICAL --> SELECT["Select Ranked Evidence"]
    MULTI --> SELECT
    SIMPLE --> SELECT
    STANDARD --> SELECT

    SELECT --> CONTEXT["1200-Word Context Budget"]
```

Query classification uses Persian and English keyword heuristics.

The adaptive mechanism controls the final evidence budget.
Initial retrieval and reranking depths remain fixed.

## 9. Computational Complexity

| Operation | Complexity |
|---|---|
| Dense vector storage | O(Nd) |
| Exhaustive dense search | O(Nd) |
| Hybrid score sorting | O(N log N) |
| Cross-encoder inference | K pair evaluations |
| Candidate sorting | O(K log K) |
| Evidence deduplication | O(M^2) pair comparisons |

N is the indexed chunk count, d is the embedding dimension,
K is the retrieval depth, and M is the reranked candidate count.

Additional costs include model inference and token processing.

## 10. Engineering Trade-offs

| Decision | Benefit | Limitation |
|---|---|---|
| In-memory indexing | Minimal infrastructure | Limited scalability |
| Hybrid retrieval | Semantic and lexical relevance | Fixed fusion weights |
| Cross-encoder | Improved relevance ranking | Additional inference latency |
| Adaptive context | Reduced redundant context | Heuristic classification |
| Hosted LLM | No local generative model required | External API dependency |
| Source identifiers | Evidence traceability | No semantic entailment guarantee |

## 11. Security and Reliability

Document ingestion and retrieval operate locally.

Selected document evidence and user questions are transmitted
to Groq during answer generation.

API credentials are loaded from environment variables.

Empty context produces an insufficient-evidence response
without invoking the hosted LLM.

Query-level exceptions are handled inside the interactive loop.

Authentication, tenant isolation, dedicated prompt-injection
defenses, and independent semantic citation verification
are not implemented.

## 12. Implementation Status

The active runtime is implemented in `demo_turborag.py`.

Reusable modules exist under `core/core/`, but their integration
into the active pipeline has not been established.

The `llm/generator.py` abstraction currently provides prompt
construction and a placeholder provider response.

The `app.py` and `utils/metrics.py` files are placeholders.

## 13. Future Architecture

- Integrate reusable pipeline modules.
- Correct package import boundaries.
- Implement the Streamlit application.
- Introduce automated evaluation and regression tests.
- Add persistent vector indexing.
- Add structured observability.
- Implement authentication and authorization.
- Evaluate retrieval weights and confidence calibration.
- Introduce reproducible dependency management.

These items are planned improvements, not implemented features.

## 14. Validation Scope

This document is based on static source-code inspection.

No new runtime benchmarks or test results are claimed.

---

**Architecture Principle:** Retrieve, refine, adapt, and generate
answers grounded in document evidence.

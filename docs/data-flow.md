# Data Flow Architecture

**Project:** Adaptive Document Intelligence RAG

**Version:** TurboRAG v3.1

**Author:** Amir Mohammad Mahmoudian

**Scope:** Runtime data transformations, component interfaces,
evidence provenance, and external trust boundaries.

---

## 1. End-to-End Data Flow

```mermaid
flowchart TD

    subgraph INPUT["01 - Input"]
        FILE["PDF / DOCX / TXT"]
        QUERY["Natural Language Query"]
        CONFIG["Environment Configuration"]
    end

    subgraph PROCESS["02 - Document Processing"]
        PARSE["Format-specific Parsing"]
        TEXT["Extracted Document Text"]
        CLEAN["Text Normalization"]
        CHUNKS["Document Chunks"]
        PARSE --> TEXT --> CLEAN --> CHUNKS
    end

    subgraph INDEX["03 - Index Construction"]
        EMB["Sentence Transformer"]
        TOK["Unicode Tokenization"]
        DENSE[("Normalized Embedding Matrix")]
        SPARSE[("BM25 Corpus Index")]
        EMB --> DENSE
        TOK --> SPARSE
    end

    subgraph SEARCH["04 - Query Processing"]
        QV["Normalized Query Vector"]
        QT["Query Tokens"]
        VS["Dense Similarity Scores"]
        BS["BM25 Relevance Scores"]
        NORM["Independent Min-Max Normalization"]
        FUSION["Weighted Hybrid Scores"]
        TOP["Top-20 Candidates"]

        QV --> VS
        QT --> BS
        VS --> NORM
        BS --> NORM
        NORM --> FUSION --> TOP
    end

    subgraph REFINE["05 - Evidence Processing"]
        CE["Cross-Encoder Reranking"]
        GATE["Quality Gate"]
        DEDUP["Jaccard Deduplication"]
        CLASS["Query Classification"]
        SELECT["Adaptive Evidence Selection"]
        CONTEXT["Context Construction"]
        MAP["Source Metadata Mapping"]

        CE --> GATE --> DEDUP --> SELECT
        CLASS --> SELECT
        SELECT --> CONTEXT
        CONTEXT --> MAP
    end

    subgraph LOCALGEN["06 - Local Generation Interface"]
        CHECK{"Context available?"}
        PROMPT["Grounded Prompt"]
        EMPTY["Insufficient Evidence Response"]
        CHECK -->|Yes| PROMPT
        CHECK -->|No| EMPTY
    end

    subgraph EXTERNAL["07 - External Trust Boundary"]
        GROQ["Groq Chat Completions API"]
    end

    subgraph RESULT["08 - Response Processing"]
        ANSWER["Answer Text"]
        CITE["Resolved Source References"]
        CONF["Heuristic Confidence"]
        METRICS["Latency and Token Usage"]
        CLI["Final CLI Output"]

        ANSWER --> CITE
        ANSWER --> CLI
        CITE --> CONF
        CITE --> CLI
        CONF --> CLI
        METRICS --> CLI
    end

    FILE --> PARSE
    CHUNKS --> EMB
    CHUNKS --> TOK

    QUERY --> QV
    QUERY --> QT
    QUERY --> CE
    QUERY --> CLASS

    DENSE --> VS
    SPARSE --> BS

    TOP --> CE
    CONTEXT --> CHECK
    MAP --> CITE

    QUERY --> PROMPT
    CONFIG --> GROQ
    PROMPT --> GROQ

    GROQ --> ANSWER
    GROQ --> METRICS
    EMPTY --> ANSWER
    SELECT --> CONF

    classDef input fill:#334155,stroke:#94a3b8,color:#ffffff
    classDef process fill:#1e3a8a,stroke:#60a5fa,color:#ffffff
    classDef index fill:#164e63,stroke:#22d3ee,color:#ffffff
    classDef evidence fill:#4c1d95,stroke:#a78bfa,color:#ffffff
    classDef external fill:#78350f,stroke:#fbbf24,color:#ffffff
    classDef output fill:#14532d,stroke:#4ade80,color:#ffffff

    class FILE,QUERY,CONFIG input
    class PARSE,TEXT,CLEAN,CHUNKS process
    class EMB,TOK,DENSE,SPARSE,QV,QT,VS,BS,NORM,FUSION,TOP index
    class CE,GATE,DEDUP,CLASS,SELECT,CONTEXT,MAP evidence
    class CHECK,PROMPT,GROQ,EMPTY external
    class ANSWER,CITE,CONF,METRICS,CLI output
```

## 2. Data Lifecycle

The active runtime follows two distinct processing phases.

### Phase A: Document Initialization

Executed once per interactive document session:

1. Initialize the embedding model and cross-encoder.
2. Initialize the Groq client.
3. Parse the supplied document.
4. Create document chunks.
5. Generate normalized dense embeddings.
6. Construct the BM25 corpus index.
7. Retain the resulting indexes in memory.

### Phase B: Query Execution

Executed independently for every non-empty question:

1. Generate a normalized query embedding.
2. Tokenize the query for lexical retrieval.
3. Compute dense and BM25 scores.
4. Normalize and combine both score arrays.
5. Retrieve up to 20 candidates.
6. Rerank and retain up to 10 candidates.
7. Apply the evidence quality gate.
8. Remove redundant passages.
9. Determine query complexity.
10. Select a query-dependent evidence budget.
11. Construct context and source metadata.
12. Generate an answer when context is available.
13. Resolve citation identifiers.
14. Estimate heuristic confidence.
15. Report the answer and runtime metrics.

## 3. Component Data Contracts

| Producer | Output | Consumer |
|---|---|---|
| parse_document | Document dictionary | create_document_chunks |
| create_document_chunks | List of chunk dictionaries | HybridRetriever.build_index |
| EmbeddingEngine.encode_texts | NumPy embedding matrix | HybridRetriever |
| HybridRetriever.tokenize | Token list | BM25Okapi |
| EmbeddingEngine.encode_query | Normalized query vector | Dense similarity scoring |
| HybridRetriever.search | Ranked candidate dictionaries | Reranker.rerank |
| Reranker.rerank | Reranked candidate dictionaries | Quality gate |
| filter_low_quality_evidence | Filtered evidence list | Deduplication |
| deduplicate_evidence | Unique evidence list | Adaptive selector |
| select_adaptive_evidence | Selected evidence and query category | Context builder |
| build_context | Context string and source metadata | Grounded generator |
| GroundedAnswerGenerator.generate | Generation result dictionary | Response processing |
| extract_citations | Resolved source metadata | Confidence estimator |
| estimate_confidence | Confidence label and score | CLI reporting |

These contracts describe the standalone implementation in
`demo_turborag.py`.

They should not be confused with the separate dataclasses
defined in `models/schemas.py`.

## 4. Dense Representation Flow

```mermaid
flowchart LR
    A["Document Chunks"] --> B["Sentence Transformer"]
    B --> C["L2-Normalized Embeddings"]
    C --> D[("N x d Embedding Matrix")]

    Q["User Query"] --> E["Same Embedding Model"]
    E --> F["Normalized Query Vector"]

    D --> G["NumPy Dot Product"]
    F --> G

    G --> H["N Dense Similarity Scores"]
```

Let:

- N represent the number of indexed chunks.
- d represent the embedding dimension.
- E represent the document embedding matrix.
- q represent the normalized query vector.

$$
E \in \mathbb{R}^{N \times d}
$$

$$
q \in \mathbb{R}^{d}
$$

The dense score vector is calculated as:

$$
s_{dense}=Eq
$$

All document chunks are scored using exhaustive in-memory
vector similarity.

## 5. Hybrid Score Transformation

```mermaid
flowchart TD
    A["Raw Dense Scores"] --> B["Min-Max Normalization"]
    C["Raw BM25 Scores"] --> D["Min-Max Normalization"]

    B --> E["Dense Weight: 0.65"]
    D --> F["BM25 Weight: 0.35"]

    E --> G["Weighted Score Fusion"]
    F --> G

    G --> H["Descending Sort"]
    H --> I["Top-20 Candidate Records"]
```

Both retrieval channels produce one score per indexed chunk.

Independent normalization maps non-constant score arrays
to the interval [0, 1].

Constant score arrays produce zero-valued normalized scores.

$$
H_i=0.65\hat{s}_{dense,i}+0.35\hat{s}_{BM25,i}
$$

Each retrieved record preserves its original chunk information
and receives additional ranking metadata:

| Field | Meaning |
|---|---|
| retrieval_rank | Position in hybrid retrieval results |
| vector_score | Normalized dense similarity |
| bm25_score | Normalized lexical relevance |
| hybrid_score | Weighted combined score |
| reranker_score | Cross-encoder score added during reranking |

## 6. Candidate Reduction Pipeline

```mermaid
flowchart TD
    A["All N Indexed Chunks"]
    A --> B["Hybrid Retrieval: Maximum 20"]
    B --> C["Cross-Encoder: Maximum 10"]
    C --> D["Quality-Filtered Evidence"]
    D --> E["Deduplicated Evidence"]
    E --> F{"Query Category"}

    F -->|Simple| G["Maximum 2"]
    F -->|Multi-fact| H["Maximum 3"]
    F -->|Standard| I["Maximum 3"]
    F -->|Analytical| J["Maximum 4"]

    G --> K["Context Builder"]
    H --> K
    I --> K
    J --> K

    K --> L["Maximum 1200 Evidence Words"]
```

The candidate count is progressively reduced before generation.

Actual counts depend on corpus size, retrieval scores,
quality filtering, deduplication and query classification.

The specified values are upper bounds, not guaranteed
numbers of retained evidence records.

## 7. Evidence Quality Flow

```mermaid
flowchart TD
    A["Reranked Candidate"] --> B{"Low-value content?"}

    B -->|Yes| REJECT["Discard Candidate"]
    B -->|No| C{"Reranker >= -5 OR Hybrid >= 0.25?"}

    C -->|No| REJECT
    C -->|Yes| D{"Jaccard similarity >= 0.65?"}

    D -->|Yes| REJECT
    D -->|No| KEEP["Retain Evidence"]
```

This diagram represents the decision logic applied by the
quality-filtering and deduplication stages.

In the implementation, quality filtering operates on the
candidate list before greedy deduplication.

## 8. Evidence Provenance

```mermaid
flowchart TD
    A["Original Document"]
    A --> B["Extracted Content"]
    B --> C["Chunk Metadata"]
    C --> D["Retrieved Evidence"]
    D --> E["Selected Context Block"]
    E --> F["SOURCE Identifier"]
    F --> G["Generated Citation"]
    G --> H["Source Metadata Lookup"]
    H --> I["Filename / Page / Chunk"]
```

The context builder assigns identifiers such as:

```text
[SOURCE_1]
Document: example.pdf
Page: 3
Chunk: 7
Content:
Selected evidence text
```

The example is illustrative and does not represent a
measured execution result.

Source metadata includes:

- Source identifier.
- Filename.
- Page number, when available.
- Chunk identifier.
- Hybrid retrieval score.
- Cross-encoder reranker score.

Citation extraction maps known identifiers back to their
source metadata.

Repeated source identifiers are removed from the returned
source list.

Unknown source identifiers are not included in the resolved
source list. This does not remove or independently verify
unsupported citations inside the generated answer text.

## 9. Context Budget Management

Selected evidence is serialized into a textual context.

The context builder maintains a running evidence-word count.

If the next evidence passage exceeds the remaining budget,
its text is truncated.

The default maximum evidence budget is 1200 words.

This limit does not include all prompt instructions and
metadata, and it is not a tokenizer-level token limit.

## 10. External Data Boundary

```mermaid
flowchart LR
    subgraph LOCAL["Local Python Application"]
        A["Original Document"]
        B["Document Chunks"]
        C[("Dense and BM25 Indexes")]
        D["Selected Evidence"]
        E["Grounded Prompt"]

        A --> B --> C --> D --> E
    end

    subgraph REMOTE["External Provider"]
        F["Groq API"]
    end

    subgraph RESPONSE["Local Response Processing"]
        G["Generated Answer"]
        H["Citation Resolution"]
        I["Confidence and Metrics"]

        G --> H --> I
    end

    E -->|"Question and selected evidence"| F
    F -->|"Answer and usage metadata"| G

    classDef local fill:#1e3a8a,stroke:#60a5fa,color:#ffffff
    classDef remote fill:#78350f,stroke:#fbbf24,color:#ffffff

    class A,B,C,D,E,G,H,I local
    class F remote
```

### Data retained within the application

- Original document processing state.
- Complete chunk collection.
- Dense embedding matrix.
- BM25 index.
- Retrieval and reranking results.

### Data transmitted externally

- User question.
- Selected evidence text.
- Source identifiers and associated context metadata.
- Grounding instructions.
- Generation configuration.

The API credential is used by the Groq client for
authentication.

The external provider's retention and privacy policies
are outside the application's direct control.

## 11. Response Data Structure

The active generator returns a dictionary with the following
fields:

| Field | Description |
|---|---|
| answer | Generated answer text |
| generation_time | Measured generation duration |
| model | Configured LLM identifier |
| prompt_tokens | Provider-reported input tokens, when available |
| completion_tokens | Provider-reported output tokens, when available |
| total_tokens | Provider-reported total tokens, when available |

The orchestrator subsequently derives:

- Resolved citations.
- Confidence score and label.
- Query classification.
- Retrieval duration.
- Reranking duration.
- Total query duration.

## 12. Runtime State and Error Handling

```mermaid
stateDiagram-v2
    [*] --> Initialization
    Initialization --> DocumentProcessing
    DocumentProcessing --> Ready

    Ready --> QueryProcessing: Non-empty question

    QueryProcessing --> Generation: Context available
    QueryProcessing --> InsufficientEvidence: Empty context

    Generation --> Response
    InsufficientEvidence --> Response

    Response --> Ready
    QueryProcessing --> QueryError: Exception
    Generation --> QueryError: Exception
    QueryError --> Ready

    Ready --> Finished: exit or quit
    Initialization --> Finished: Startup failure
    DocumentProcessing --> Finished: Processing failure

    Finished --> [*]
```

The interactive query loop retains the loaded document
after handled query-level errors.

The diagram represents logical runtime states rather than
an explicitly implemented state-machine framework.

## 13. Observability Data

The runtime reports initialization and document-processing
information, including:

- Model loading time.
- Parsing time.
- Chunking time.
- Index construction time.
- Total document processing time.

Query reporting includes:

- Hybrid candidate count.
- Reranked candidate count.
- Quality-filtered evidence count.
- Deduplicated evidence count.
- Selected evidence count.
- Query category.
- Retrieval and reranking latency.
- Generation latency.
- Total query latency.
- Token usage, when available.
- Heuristic confidence.

These measurements are diagnostic runtime outputs, not
a production monitoring or distributed tracing system.

## 14. Data Integrity and Limitations

| Area | Current Limitation |
|---|---|
| Document extraction | No dedicated OCR pipeline |
| Chunk provenance | Depends on original parser metadata |
| Index persistence | Session-local in-memory state |
| Score normalization | Relative to indexed corpus |
| Evidence selection | Rule-based heuristic |
| Citation resolution | Identifier matching, not entailment validation |
| Confidence | Uncalibrated heuristic |
| External processing | Selected evidence leaves the local application |
| Schema integration | Shared dataclasses are not established as active runtime contracts |

## 15. Source Traceability

The documented data flow is based on these runtime symbols
in `demo_turborag.py`:

- parse_document
- create_document_chunks
- EmbeddingEngine
- HybridRetriever
- Reranker
- filter_low_quality_evidence
- deduplicate_evidence
- classify_query_complexity
- select_adaptive_evidence
- build_context
- build_prompt
- GroundedAnswerGenerator
- extract_citations
- estimate_confidence
- run_pipeline

This document is based on static inspection.

No new runtime measurements, benchmark results, or
production deployment claims are introduced.

---

[Return to README](../README.md) |
[System Architecture](architecture.md) |
[Engineering Decisions](design-decisions.md)

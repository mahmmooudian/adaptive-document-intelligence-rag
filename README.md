<div align="center">

# Adaptive Document Intelligence RAG

### TurboRAG v3.1 | Adaptive Evidence Retrieval & Grounded Generation

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Sentence_Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-F55036?style=for-the-badge)
![RAG](https://img.shields.io/badge/Adaptive_RAG-6D28D9?style=for-the-badge)

![Version](https://img.shields.io/badge/version-3.1-blue)
![Status](https://img.shields.io/badge/status-technical_PoC-orange)
![License](https://img.shields.io/github/license/mahmmooudian/adaptive-document-intelligence-rag)

**Hybrid Information Retrieval | Cross-Encoder Reranking |
Adaptive Context Allocation | Citation-Grounded LLMs**

An inspectable document intelligence system that combines
multilingual semantic retrieval, probabilistic lexical ranking,
adaptive evidence allocation, and grounded language model generation.

[Architecture](#high-level-architecture) ·
[Methodology](#technical-methodology) ·
[Performance](#reference-performance) ·
[Documentation](#engineering-documentation) ·
[Installation](#quick-start)

</div>

---

## Executive Summary

Adaptive Document Intelligence RAG is a technical proof of concept
for evidence-oriented question answering over PDF, DOCX and TXT
documents.

Unlike a conventional chatbot that relies primarily on model
knowledge, TurboRAG constructs an in-memory document index,
retrieves relevant passages, refines evidence through multi-stage
ranking, and supplies selected context to a hosted language model.

The system is designed around five engineering objectives:

- Complementary semantic and lexical retrieval.
- Bounded cross-encoder inference.
- Query-dependent evidence allocation.
- Traceable document-level and page-level provenance.
- Inspectable runtime and token-consumption metrics.

The active implementation is a standalone Python CLI application.

---

## Problem Statement

Conventional Retrieval-Augmented Generation pipelines face
several architectural challenges:

| Challenge | Architectural Response |
|---|---|
| Semantic mismatch | Multilingual dense embeddings |
| Exact terminology and identifiers | BM25 lexical retrieval |
| Weak initial ranking | Cross-encoder reranking |
| Irrelevant passages | Evidence quality gate |
| Redundant context | Jaccard-based deduplication |
| Fixed context allocation | Query-dependent evidence selection |
| Unsupported LLM generation | Evidence-constrained prompting |
| Limited source traceability | Explicit source identifiers |
| Unobservable execution | Runtime and token metrics |

TurboRAG addresses these challenges through a staged retrieval
and evidence refinement architecture.

The effectiveness of individual mechanisms remains subject
to controlled evaluation.

---

## High-Level Architecture

```mermaid
flowchart TB

    subgraph INPUT["01 - Input Layer"]
        DOC["PDF / DOCX / TXT"]
        USER["Natural Language Query - CLI"]
    end

    subgraph INGEST["02 - Document Ingestion"]
        PARSER["Multi-format Parser"]
        CLEAN["Text Normalization"]
        CHUNK["Page-aware Chunking"]

        PARSER --> CLEAN --> CHUNK
    end

    subgraph INDEX["03 - In-Memory Indexing"]
        EMB["Sentence Transformer"]
        TOK["Unicode Tokenization"]
        DENSE[("Dense Embedding Matrix")]
        BM25[("BM25 Corpus Index")]

        EMB --> DENSE
        TOK --> BM25
    end

    subgraph RETRIEVAL["04 - Hybrid Retrieval Engine"]
        QV["Query Embedding"]
        QT["Query Tokens"]

        VECTOR["Dense Similarity"]
        LEXICAL["BM25 Relevance"]

        N1["Min-Max Normalization"]
        N2["Min-Max Normalization"]

        FUSION["Weighted Fusion - 65% / 35%"]
        TOP20["Top-20 Candidates"]

        QV --> VECTOR --> N1
        QT --> LEXICAL --> N2

        N1 --> FUSION
        N2 --> FUSION

        FUSION --> TOP20
    end

    subgraph EVIDENCE["05 - Adaptive Evidence Engine"]
        CE["Cross-Encoder Reranking"]
        TOP10["Top-10 Candidates"]
        GATE["Evidence Quality Gate"]
        DEDUP["Jaccard Deduplication"]
        CLASSIFY["Query Complexity Classification"]
        ADAPT["Adaptive Evidence Allocation"]
        CONTEXT["Context Budget and Source Mapping"]

        CE --> TOP10 --> GATE --> DEDUP
        DEDUP --> ADAPT
        CLASSIFY --> ADAPT
        ADAPT --> CONTEXT
    end

    subgraph GENERATION["06 - Generation Interface"]
        CHECK{"Usable Context?"}
        PROMPT["Grounded Prompt Construction"]
        EMPTY["Insufficient Evidence Response"]

        CHECK -->|Yes| PROMPT
        CHECK -->|No| EMPTY
    end

    subgraph EXTERNAL["External Service Boundary"]
        GROQ["Groq Hosted LLM"]
    end

    subgraph RESPONSE["07 - Response Processing"]
        ANSWER["Answer Text"]
        CITE["Citation Resolution"]
        CONF["Heuristic Confidence"]
        METRICS["Latency and Token Metrics"]
        OUTPUT["Final CLI Response"]

        ANSWER --> CITE
        ANSWER --> OUTPUT
        CITE --> CONF
        CITE --> OUTPUT
        CONF --> OUTPUT
        METRICS --> OUTPUT
    end

    DOC --> PARSER

    CHUNK --> EMB
    CHUNK --> TOK

    USER --> QV
    USER --> QT
    USER --> CE
    USER --> CLASSIFY

    DENSE --> VECTOR
    BM25 --> LEXICAL

    TOP20 --> CE
    CONTEXT --> CHECK
    CONTEXT --> CITE

    USER --> PROMPT
    PROMPT --> GROQ

    GROQ --> ANSWER
    GROQ --> METRICS

    EMPTY --> ANSWER
    ADAPT --> CONF

    classDef input fill:#334155,stroke:#94a3b8,color:#ffffff
    classDef ingestion fill:#1e3a8a,stroke:#60a5fa,color:#ffffff
    classDef retrieval fill:#164e63,stroke:#22d3ee,color:#ffffff
    classDef evidence fill:#4c1d95,stroke:#a78bfa,color:#ffffff
    classDef generation fill:#78350f,stroke:#fbbf24,color:#ffffff
    classDef response fill:#14532d,stroke:#4ade80,color:#ffffff

    class DOC,USER input
    class PARSER,CLEAN,CHUNK ingestion
    class EMB,TOK,DENSE,BM25,QV,QT,VECTOR,LEXICAL,N1,N2,FUSION,TOP20 retrieval
    class CE,TOP10,GATE,DEDUP,CLASSIFY,ADAPT,CONTEXT evidence
    class CHECK,PROMPT,EMPTY,GROQ generation
    class ANSWER,CITE,CONF,METRICS,OUTPUT response
```

The architecture represents logical layers within a single-process
Python application, with an external hosted generation service.

**Detailed architecture:** [System Architecture](docs/architecture.md)

---

## System Characteristics

| Dimension | Implementation |
|---|---|
| Architecture pattern | Multi-stage retrieval and generation pipeline |
| Execution model | Single-process interactive application |
| Document formats | PDF, DOCX, TXT |
| Retrieval paradigm | Dense and sparse hybrid search |
| Dense index | In-memory NumPy embedding matrix |
| Sparse index | BM25Okapi |
| Ranking strategy | Bi-encoder retrieval and cross-encoder reranking |
| Evidence allocation | Rule-based adaptive selection |
| Generation provider | Groq |
| Provenance | Source, filename, page and chunk metadata |
| Confidence | Composite heuristic |
| Interface | Command-line interface |
| Deployment maturity | Technical proof of concept |

---

## Technical Methodology

### 1. Document Ingestion

Documents are parsed into text and segmented into evidence units.

The ingestion stage supports Persian character normalization,
whitespace normalization, document cleaning and chunk creation.

```mermaid
flowchart LR
    A["PDF / DOCX / TXT"] --> B["Parser"]
    B --> C["Text Normalization"]
    C --> D["Chunking"]
    D --> E["Chunks and Source Metadata"]
```

| Configuration | Default |
|---|---:|
| Target chunk size | 180 words |
| Maximum chunk size | 260 words |
| Chunk overlap | 40 words |

Page-level provenance is retained when available.

### 2. Dense Semantic Retrieval

The embedding engine uses:

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

Document and query vectors are L2-normalized.

Given an embedding matrix E and normalized query vector q,
the dense similarity vector is calculated as:

$$
s_{dense}=Eq
$$

The current implementation performs exhaustive vector scoring
using NumPy.

### 3. Sparse Lexical Retrieval

BM25Okapi calculates document relevance from query-term
frequency, corpus-level term rarity and document-length
normalization.

The conventional BM25 scoring formulation is:

$$
BM25(q,D)=\sum_{t\in q}IDF(t)
\frac{f(t,D)(k_1+1)}
{f(t,D)+k_1(1-b+b|D|/avgdl)}
$$

BM25 complements dense embeddings when exact terminology,
identifiers and document-specific vocabulary are important.

The implementation delegates BM25 scoring to `rank_bm25`.

### 4. Hybrid Score Fusion

Dense and sparse scores are independently normalized:

$$
\hat{s}_i=\frac{s_i-s_{min}}{s_{max}-s_{min}}
$$

Constant score arrays are mapped to zero.

The hybrid ranking function is:

$$
H_i=0.65\hat{s}_{dense,i}+0.35\hat{s}_{BM25,i}
$$

```mermaid
flowchart LR
    A["Dense Similarity"] --> B["Normalization"]
    C["BM25 Score"] --> D["Normalization"]

    B --> E["Weight 0.65"]
    D --> F["Weight 0.35"]

    E --> G["Hybrid Score"]
    F --> G

    G --> H["Top-20 Candidates"]
```

The fusion weights are configured defaults rather than
experimentally established optimal parameters.

### 5. Cross-Encoder Reranking

The reranking model is:

`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`

Unlike independent query and document embeddings,
a cross-encoder evaluates query-passage pairs jointly.

$$
r_i=f_{\theta}(q,c_i)
$$

Up to 20 retrieved passages are evaluated and up to 10
reranked candidates are retained.

This bounds expensive pairwise model inference to a smaller
candidate set.

### 6. Evidence Quality Gate

Low-value passages are removed using lexical heuristics.

Remaining candidates are accepted when either relevance
condition is satisfied:

$$
R_i\geq -5.0 \lor H_i\geq 0.25
$$

The OR condition is intentionally permissive relative to
an AND-based gate.

Threshold effectiveness requires empirical validation.

### 7. Redundancy Reduction

Evidence deduplication uses normalized word-set Jaccard
similarity:

$$
J(A,B)=\frac{|A\cap B|}{|A\cup B|}
$$

A candidate is discarded when its similarity to previously
retained evidence is at least 0.65.

This reduces lexical overlap but does not guarantee
semantic deduplication.

---

## Adaptive Evidence Selection

The defining adaptive mechanism in TurboRAG v3.1 is
query-dependent context allocation.

```mermaid
flowchart TD
    Q["User Question"] --> A{"Analytical Marker?"}

    A -->|Yes| ANALYTICAL["Analytical - Up to 4"]
    A -->|No| B{"Connector Marker?"}

    B -->|Yes| MULTI["Multi-fact - Up to 3"]
    B -->|No| C{"12 Words or Fewer?"}

    C -->|Yes| SIMPLE["Simple - Up to 2"]
    C -->|No| STANDARD["Standard - Up to 3"]

    ANALYTICAL --> E["Selected Evidence"]
    MULTI --> E
    SIMPLE --> E
    STANDARD --> E

    E --> CONTEXT["1200-Word Evidence Budget"]

    classDef decision fill:#78350f,stroke:#fbbf24,color:#ffffff
    classDef selected fill:#4c1d95,stroke:#a78bfa,color:#ffffff
    classDef result fill:#14532d,stroke:#4ade80,color:#ffffff

    class A,B,C decision
    class ANALYTICAL,MULTI,SIMPLE,STANDARD selected
    class E,CONTEXT result
```

| Query Category | Maximum Evidence |
|---|---:|
| Simple | 2 chunks |
| Multi-fact | 3 chunks |
| Standard | 3 chunks |
| Analytical | 4 chunks |

The classifier uses Persian and English keyword markers,
connectors and question length.

This mechanism adapts the final evidence budget, not the
initial retrieval depth or fusion weights.

Potential token-efficiency and answer-quality improvements
remain hypotheses until evaluated through controlled studies.

---

## Grounded Generation

The selected passages are serialized into source-labeled
context blocks and supplied to the configured Groq model.

Default generation configuration:

| Parameter | Value |
|---|---|
| Provider | Groq |
| Model | openai/gpt-oss-20b |
| Temperature | 0 |
| Maximum completion tokens | 500 |
| Streaming | Disabled |
| Evidence budget | 1200 words |

The model is instructed to answer using supplied evidence
and cite factual claims.

If context is empty, the application returns an
insufficient-evidence response without making a generation call.

### Evidence Provenance

```text
[SOURCE_1]
Document: example.pdf
Page: 3
Chunk: 7

Content:
Selected supporting evidence.
```

The example illustrates the source representation.

Generated citation identifiers are resolved against known
source metadata.

This mechanism improves traceability but does not
independently verify factual entailment.

---

## Confidence Estimation

The diagnostic confidence heuristic combines retrieval
relevance, reranker output and citation coverage.

$$
C=0.45H+0.40\sigma(R+3)+0.15S
$$

Where:

- H is the clipped hybrid score of the first selected passage.
- R is the cross-encoder score of that passage.
- S is the ratio of resolved sources to selected evidence.
- Sigma denotes the logistic sigmoid function.

| Confidence Label | Score |
|---|---|
| High | C >= 0.70 |
| Medium | 0.45 <= C < 0.70 |
| Low | C < 0.45 |

Empty evidence produces a Low label with a zero score.

The score is not a calibrated probability of correctness.

---

## Execution Sequence

```mermaid
sequenceDiagram
    actor User
    participant CLI as Pipeline Orchestrator
    participant RET as Hybrid Retriever
    participant CE as Cross Encoder
    participant E as Evidence Engine
    participant G as Groq API

    User->>CLI: Provide document path
    CLI->>CLI: Parse and chunk document
    CLI->>RET: Build dense and sparse indexes

    loop Interactive Questions
        User->>CLI: Ask question
        CLI->>RET: Hybrid retrieval
        RET-->>CLI: Up to 20 candidates

        CLI->>CE: Rerank query-passage pairs
        CE-->>CLI: Up to 10 candidates

        CLI->>E: Filter and deduplicate
        E->>E: Classify query
        E->>E: Allocate adaptive evidence
        E-->>CLI: Selected context and sources

        alt Context available
            CLI->>G: Grounded prompt
            G-->>CLI: Generated response
        else Empty context
            CLI->>CLI: Insufficient evidence response
        end

        CLI->>CLI: Resolve citations and confidence
        CLI-->>User: Answer, sources and metrics
    end
```

---

## Reference Performance

The previously documented reference execution used
`test_document.pdf`.

<div align="center">

| Document Pages | Generated Chunks | Query Latency | Total Tokens |
|:---:|:---:|:---:|:---:|
| 14 | 25 | 4.164 s | 1,429 |

</div>

### Latency Breakdown

| Stage | Duration | Share |
|---|---:|---:|
| Hybrid retrieval | 0.019 s | 0.46% |
| Cross-encoder reranking | 2.523 s | 60.59% |
| LLM generation | 1.615 s | 38.78% |
| Residual overhead | 0.007 s | 0.17% |
| **Total** | **4.164 s** | **100%** |

```mermaid
pie showData
    title Reference Query Latency
    "Hybrid Retrieval" : 0.019
    "Cross-Encoder Reranking" : 2.523
    "LLM Generation" : 1.615
    "Residual Overhead" : 0.007
```

### Token Consumption

| Metric | Tokens |
|---|---:|
| Prompt | 1355 |
| Completion | 74 |
| Total | 1429 |

Cross-encoder reranking represents approximately 60.6%
of the reported query latency in this reference execution.

These measurements originate from a single previously
documented development run. They have not been independently
reproduced during this documentation revision and should
not be interpreted as formal benchmarks.

[Detailed Evaluation Protocol](docs/validation.md)

---

## Computational Complexity

Let N denote the number of indexed chunks, d the embedding
dimension, K the retrieval depth and M the reranked depth.

| Operation | Scaling Behavior |
|---|---|
| Dense vector storage | O(Nd) |
| Exhaustive vector scoring | O(Nd) |
| Hybrid score sorting | O(N log N) |
| Cross-encoder inference | K pair evaluations |
| Reranker sorting | O(K log K) |
| Greedy deduplication | O(M^2) pair comparisons |

Additional costs include model inference, lexical scoring,
token processing and external generation latency.

---

## Engineering Trade-offs

| Decision | Benefit | Limitation |
|---|---|---|
| Hybrid retrieval | Complementary relevance signals | Fixed fusion weights |
| In-memory indexing | Minimal infrastructure | Limited corpus scalability |
| Cross-encoder reranking | Joint relevance estimation | Additional inference cost |
| Adaptive evidence | Query-dependent context | Heuristic classification |
| Jaccard deduplication | Reduced lexical redundancy | Limited semantic awareness |
| Hosted LLM | No local generative model | External dependency |
| Source identifiers | Traceable evidence | No semantic verification |
| Heuristic confidence | Inspectable diagnostic signal | Uncalibrated correctness |

[Architecture Decision Records](docs/design-decisions.md)

---

## Repository Structure

```text
adaptive-document-intelligence-rag/
|
|-- demo_turborag.py
|-- app.py
|-- requirements.txt
|-- README.md
|-- LICENSE
|-- .env.example
|-- .gitignore
|-- test_document.pdf
|
|-- core/
|   |-- __init__.py
|   `-- core/
|       |-- parser.py
|       |-- cleaner.py
|       |-- chunker.py
|       |-- embeddings.py
|       |-- retriever.py
|       |-- reranker.py
|       `-- context_builder.py
|
|-- llm/
|   |-- __init__.py
|   `-- generator.py
|
|-- models/
|   |-- __init__.py
|   `-- schemas.py
|
|-- utils/
|   |-- __init__.py
|   `-- metrics.py
|
|-- data/
|   `-- .gitkeep
|
`-- docs/
    |-- architecture.md
    |-- data-flow.md
    |-- design-decisions.md
    `-- validation.md
```

### Implementation Boundaries

- `demo_turborag.py` contains the active executable pipeline.
- `core/core/` contains reusable component implementations.
- `models/schemas.py` defines shared data structures.
- `llm/generator.py` provides a preliminary generation abstraction.
- `app.py` and `utils/metrics.py` are placeholders.

The modular components are not established as the active
standalone runtime architecture.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Programming language | Python |
| Numerical computation | NumPy |
| PDF extraction | PyMuPDF |
| Word extraction | python-docx |
| Embedding framework | Sentence Transformers |
| Sparse retrieval | rank-bm25 |
| Reranking | Sentence Transformers CrossEncoder |
| LLM inference | Groq SDK |
| Configuration | python-dotenv |
| Interaction | Python CLI |
| Documentation | Markdown and Mermaid |

---

## Quick Start

### Clone

```bash
git clone https://github.com/mahmmooudian/adaptive-document-intelligence-rag.git
cd adaptive-document-intelligence-rag
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Configure Environment

Create a `.env` file in the repository root:

```dotenv
GROQ_API_KEY=your_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Never commit API credentials.

### Run the Application

Windows:

```powershell
.\.venv\Scripts\python.exe demo_turborag.py
```

Linux / macOS:

```bash
python demo_turborag.py
```

Provide a supported document path and ask natural-language
questions through the interactive terminal.

Enter `exit` or `quit` to finish the session.

The embedding and reranking models may require downloads
on first use. Hosted generation requires internet access
and valid Groq credentials.

---

## Engineering Documentation

| Document | Technical Coverage |
|---|---|
| [System Architecture](docs/architecture.md) | High-level and low-level architecture, sequence diagrams, mathematical foundations |
| [Data Flow Architecture](docs/data-flow.md) | Data contracts, indexing, evidence lifecycle and trust boundaries |
| [Engineering Decisions](docs/design-decisions.md) | Architecture decision records, trade-offs and engineering risks |
| [Testing and Validation](docs/validation.md) | Reference execution, evaluation metrics, proposed tests and benchmark methodology |

---

## Security and Trust Boundaries

```mermaid
flowchart LR
    subgraph LOCAL["Local Application"]
        A["Document"]
        B["Local Retrieval"]
        C["Selected Evidence"]
        A --> B --> C
    end

    subgraph REMOTE["External Provider"]
        D["Groq API"]
    end

    C -->|"Question and evidence"| D
    D -->|"Generated answer"| E["Local Response Processing"]

    classDef local fill:#1e3a8a,stroke:#60a5fa,color:#ffffff
    classDef external fill:#78350f,stroke:#fbbf24,color:#ffffff

    class A,B,C,E local
    class D external
```

Document ingestion, embedding, lexical retrieval and reranking
operate within the local application.

Selected evidence and user questions are transmitted externally
during hosted LLM generation.

The current implementation does not establish:

- Authentication and authorization.
- Multi-tenant isolation.
- Dedicated prompt-injection defenses.
- Semantic citation verification.
- Production observability.
- Persistent encrypted document storage.

Evaluate the provider's data-handling policies before using
confidential or regulated documents.

---

## Limitations and Research Directions

### Current Limitations

- Session-local in-memory indexes.
- Fixed hybrid fusion weights.
- Heuristic query classification.
- No dedicated OCR pipeline.
- No established formal retrieval evaluation suite.
- Uncalibrated confidence scores.
- Unpinned dependency versions.
- External generation dependency.
- Incomplete modular integration.
- No implemented Streamlit interface in `app.py`.

### Proposed Development Roadmap

```mermaid
flowchart LR
    A["Current PoC"] --> B["Modular Integration"]
    B --> C["Automated Evaluation"]
    C --> D["Persistent Retrieval"]
    D --> E["Application and Security Layers"]

    classDef current fill:#14532d,stroke:#4ade80,color:#ffffff
    classDef future fill:#334155,stroke:#94a3b8,color:#ffffff

    class A current
    class B,C,D,E future
```

Future work includes retrieval ablation studies,
adaptive-depth retrieval, confidence calibration,
persistent vector indexing, automated regression tests,
and application-level security.

These are proposed extensions, not implemented capabilities.

---

## Author

**Amir Mohammad Mahmoudian**

AI Engineer focused on Retrieval-Augmented Generation,
LLM applications, intelligent agents, machine learning,
and applied AI systems.

[GitHub](https://github.com/mahmmooudian) |
[LinkedIn](https://www.linkedin.com/in/amirmohmmadmahmoudian/) |
[Portfolio](https://mahmmooudian.github.io/)

## License

See [LICENSE](LICENSE) for usage and distribution terms.

---

<div align="center">

### Retrieve. Refine. Adapt. Generate.

**Evidence-oriented intelligence through inspectable AI architecture.**

</div>

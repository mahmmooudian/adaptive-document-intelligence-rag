<div align="center">

# Adaptive Document Intelligence RAG

### Hybrid Retrieval, Cross-Encoder Reranking & Grounded Document Question Answering

**RAG · LLM Applications · Hybrid Search · Multilingual Embeddings · Cross-Encoder Reranking · Groq**

A document-intelligence system that transforms **PDF, DOCX, and TXT files** into a searchable knowledge layer and generates **source-grounded answers with citations** using a hybrid Retrieval-Augmented Generation pipeline.

[Overview](#overview) ·
[Architecture](#high-level-architecture) ·
[Retrieval](#hybrid-retrieval) ·
[Reranking](#cross-encoder-reranking) ·
[Generation](#grounded-generation) ·
[Quick Start](#quick-start) ·
[Reference Run](#reference-run) ·
[Limitations](#limitations)

</div>

---

## Overview

**Adaptive Document Intelligence RAG** is a technical RAG demonstrator designed for intelligent question answering over private document collections.

Instead of relying on a language model's internal knowledge alone, the system retrieves relevant evidence directly from uploaded documents and provides that evidence to the LLM before answer generation.

The pipeline combines:

- Multi-format document parsing
- Page-aware text extraction
- Document chunking
- Multilingual semantic embeddings
- BM25 lexical retrieval
- Dense vector retrieval
- Hybrid score fusion
- Cross-Encoder reranking
- Evidence deduplication
- Grounded LLM generation
- Source citations
- Confidence estimation
- Latency and token metrics
- Streamlit-based document interaction

The goal is to demonstrate a **transparent and inspectable RAG workflow** rather than a black-box chatbot.

---

## Key Capabilities

### Document Intelligence

- PDF parsing with page awareness
- DOCX text extraction
- TXT ingestion
- Document cleaning
- Chunk generation
- Source metadata preservation
- Page-level citation support
- Runtime document upload through Streamlit

### Retrieval

- Multilingual dense embeddings
- In-memory semantic vector search
- BM25 lexical retrieval
- Hybrid dense + sparse ranking
- Score normalization
- Configurable retrieval weighting
- Evidence deduplication

### Reranking

- Cross-Encoder relevance scoring
- Query-document pair evaluation
- Candidate refinement after hybrid retrieval
- Higher-quality context selection before generation

### Grounded Generation

- Groq-hosted LLM inference
- Context-constrained answer generation
- Explicit source identifiers
- Citation extraction
- Retrieved-evidence traceability
- Prompt and completion token tracking

### User Experience

- Streamlit interface
- Document upload
- Natural-language questions
- Generated answers
- Source references
- Confidence information
- Query latency metrics

---

# High-Level Architecture

```mermaid
flowchart TD
    A[PDF / DOCX / TXT] --> B[Document Parser]

    B --> C[Text Cleaning]
    C --> D[Page-Aware Chunking]

    D --> E1[Dense Embedding Model]
    D --> E2[BM25 Index]

    E1 --> F1[Semantic Vector Search]
    E2 --> F2[Lexical Search]

    F1 --> G[Score Normalization & Hybrid Fusion]
    F2 --> G

    G --> H[Candidate Evidence]
    H --> I[Cross-Encoder Reranking]

    I --> J[Evidence Deduplication]
    J --> K[Grounded Context]

    L[User Question] --> M[Query Representation]
    M --> F1
    M --> F2
    L --> I

    K --> N[Groq LLM]
    L --> N

    N --> O[Grounded Answer]
    O --> P[Citation Extraction]
    O --> Q[Confidence & Runtime Metrics]
```

The system separates **retrieval**, **reranking**, and **generation** into distinct stages so that each component can be inspected and improved independently.

---

## End-to-End RAG Workflow

```mermaid
flowchart LR
    A[Upload Document] --> B[Parse Text]
    B --> C[Create Chunks]
    C --> D[Build Dense Representations]
    C --> E[Build BM25 Index]

    F[User Question] --> G[Hybrid Retrieval]

    D --> G
    E --> G

    G --> H[Cross-Encoder Reranking]
    H --> I[Select Evidence]
    I --> J[Build Grounded Prompt]
    J --> K[LLM Generation]
    K --> L[Answer + Citations]
```

---

# Document Ingestion

## Supported Formats

The current implementation supports:

| Format | Processing |
|---|---|
| **PDF** | PyMuPDF text extraction with page awareness |
| **DOCX** | `python-docx` document parsing |
| **TXT** | UTF-8 plain-text loading |

---

## PDF Processing

PDF documents are parsed with **PyMuPDF**.

Text is extracted page by page so source metadata can retain page-level provenance.

Conceptually:

```text
PDF
 │
 ├── Page 1 ──► Text
 ├── Page 2 ──► Text
 ├── Page 3 ──► Text
 │
 └── ...
        │
        ▼
   Page-Aware Chunks
```

Preserving page information improves answer traceability and makes generated citations more useful.

---

## DOCX Processing

Microsoft Word documents are parsed with `python-docx`.

Paragraph text is extracted and normalized before chunking.

---

## TXT Processing

Plain-text documents are loaded directly using UTF-8 encoding.

This keeps the ingestion path lightweight for already-clean text sources.

---

# Chunking & Evidence Representation

Documents are divided into manageable evidence units before retrieval.

Each chunk retains metadata that can be used to identify its source.

The chunking stage is responsible for balancing:

- Retrieval precision
- Context completeness
- Citation granularity
- Prompt size

The current system uses page-aware chunks for document retrieval and grounding.

---

# Hybrid Retrieval

The retrieval layer combines **semantic similarity** and **lexical relevance**.

This addresses a common limitation of single-retriever RAG systems.

Semantic retrieval is effective when the query and document express the same concept using different wording.

BM25 performs well when exact terms, identifiers, names, or technical vocabulary matter.

Combining both signals produces more robust candidate retrieval.

---

## Dense Semantic Retrieval

The embedding model is:

```text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

This model provides multilingual sentence embeddings suitable for semantic similarity.

Document chunks are embedded and normalized.

At query time:

```mermaid
flowchart LR
    A[User Query] --> B[Embedding Model]
    B --> C[Query Vector]

    D[Chunk Embeddings] --> E[Vector Similarity]
    C --> E

    E --> F[Semantic Ranking]
```

The current implementation performs vector similarity directly in memory using **NumPy** rather than relying on an external vector database.

---

## BM25 Retrieval

Sparse lexical retrieval is implemented using:

```text
rank_bm25.BM25Okapi
```

BM25 complements semantic search by emphasizing direct lexical overlap between the query and document chunks.

This is especially useful for:

- Contract identifiers
- Product codes
- Technical terms
- Names
- Exact terminology
- Rare document-specific phrases

---

## Hybrid Score Fusion

Dense and BM25 scores are normalized before combination.

The current retrieval weighting is:

```text
Dense Semantic Retrieval : 0.65
BM25 Lexical Retrieval    : 0.35
```

Conceptually:

```text
Hybrid Score
    =
0.65 × Dense Score
    +
0.35 × BM25 Score
```

The hybrid score is used to select candidate evidence for the reranking stage.

> These weights are implementation defaults rather than universally optimal retrieval parameters.

---

# Cross-Encoder Reranking

Initial retrieval prioritizes speed and recall.

The candidate set is then reranked using a more computationally expensive Cross-Encoder.

The reranker is:

```text
cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
```

The model evaluates the query and each candidate passage jointly.

```mermaid
flowchart TD
    A[Hybrid Retrieval Candidates] --> B[Query + Passage Pairs]
    B --> C[Cross-Encoder]
    C --> D[Relevance Scores]
    D --> E[Sorted Evidence]
    E --> F[Top Context]
```

This two-stage strategy provides a useful engineering trade-off:

**Fast Retrieval → Precise Reranking**

rather than applying an expensive Cross-Encoder to the entire document collection.

---

## Evidence Deduplication

Retrieved passages may contain overlapping or redundant information.

Before generation, evidence is deduplicated to reduce:

- Repeated context
- Prompt-token waste
- Duplicate citations
- Overrepresentation of a single passage

The resulting evidence set is then passed to the generation layer.

---

# Grounded Generation

Answer generation uses the **Groq API**.

The default model configuration is:

```text
openai/gpt-oss-20b
```

The LLM receives:

1. The user's question
2. Retrieved and reranked evidence
3. Source identifiers
4. Grounding instructions

The generation layer is instructed to answer using retrieved context rather than unsupported external assumptions.

```mermaid
flowchart TD
    A[User Question] --> D[Grounded Prompt]
    B[Selected Evidence] --> D
    C[Source Metadata] --> D

    D --> E[Groq LLM]

    E --> F[Generated Answer]
    F --> G[Source Citations]
```

---

## Source Citations

Evidence blocks receive source identifiers such as:

```text
[SOURCE_1]
[SOURCE_2]
[SOURCE_3]
```

The generated answer can reference these identifiers.

The application extracts source references from generated output and maps them back to retrieved evidence.

Citation parsing supports source-ID patterns used in the grounded-generation prompt.

This improves traceability between generated claims and document evidence.

---

## Grounding Philosophy

The system follows a simple principle:

> **Retrieve evidence first. Generate second.**

The LLM is used as a synthesis layer rather than as the primary source of document-specific knowledge.

This design reduces—but does not eliminate—the risk of unsupported generation.

---

# Confidence & Runtime Metrics

The application exposes additional metadata alongside generated answers.

This includes:

- Retrieval latency
- Reranking latency
- Generation latency
- Total query time
- Prompt tokens
- Completion tokens
- Total tokens
- Confidence estimate

The confidence value is a **demonstration heuristic** derived from retrieval and reranking signals.

It should not be interpreted as a calibrated probability that an answer is factually correct.

---

# Reference Run

A documented reference execution used:

```text
test_document.pdf
```

### Document Processing

| Metric | Result |
|---|---:|
| Pages | **14** |
| Extracted characters | **21,073** |
| Generated chunks | **25** |

### Query Performance

| Stage | Time |
|---|---:|
| Hybrid Retrieval | **0.019 s** |
| Cross-Encoder Reranking | **2.523 s** |
| LLM Generation | **1.615 s** |
| Total Query Time | **4.164 s** |

### Token Usage

| Metric | Tokens |
|---|---:|
| Prompt | **1,355** |
| Completion | **74** |
| Total | **1,429** |

The reference run produced a grounded answer with document-source citations.

> These measurements represent one development run and are not presented as formal performance benchmarks. Runtime depends on hardware, network latency, model availability, document size, and query complexity.

---

## Streamlit Interface

The project includes a Streamlit application for interactive document Q&A.

The interface supports:

- Document upload
- Document processing
- Natural-language questions
- Grounded answer generation
- Citation display
- Confidence reporting
- Runtime metrics

Uploaded files can be stored as runtime working copies in:

```text
.turborag_uploads/
```

This directory is part of the application's runtime workflow rather than the retrieval architecture itself.

---

# Quick Start

## 1. Clone the Repository

```bash
git clone https://github.com/mahmmooudian/adaptive-document-intelligence-rag.git
cd adaptive-document-intelligence-rag
```

---

## 2. Create a Virtual Environment

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Windows Command Prompt

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

## 3. Install Dependencies

If the repository contains `requirements.txt`:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The core implementation relies on:

```text
numpy
pymupdf
python-docx
python-dotenv
groq
rank-bm25
sentence-transformers
streamlit
```

---

## 4. Configure Groq

Create a local `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

> Never commit API keys or secrets to Git.

---

## 5. Run the CLI Demonstrator

```bash
python demo_turborag.py
```

On Windows, the development workflow can also be executed with:

```powershell
python -B .\demo_turborag.py
```

---

## 6. Run the Streamlit Application

```bash
streamlit run app.py
```

Streamlit will provide a local browser interface for document upload and question answering.

---

## Development Validation

Python files can be syntax-checked before execution:

```bash
python -m py_compile demo_turborag.py
python -m py_compile app.py
```

---

# Technology Stack

| Area | Technology |
|---|---|
| **Language** | Python |
| **PDF Parsing** | PyMuPDF |
| **DOCX Parsing** | python-docx |
| **Dense Embeddings** | Sentence Transformers |
| **Embedding Model** | `paraphrase-multilingual-MiniLM-L12-v2` |
| **Vector Similarity** | NumPy |
| **Sparse Retrieval** | BM25 / `rank-bm25` |
| **Reranking** | Sentence Transformers CrossEncoder |
| **Reranker Model** | `mmarco-mMiniLMv2-L12-H384-v1` |
| **LLM Provider** | Groq |
| **Default LLM** | `openai/gpt-oss-20b` |
| **Environment Config** | python-dotenv |
| **Interface** | Streamlit |

---

## Project Structure

```text
adaptive-document-intelligence-rag/
│
├── app.py
├── demo_turborag.py
├── test_document.pdf
├── requirements.txt
├── README.md
│
└── .turborag_uploads/
    └── runtime document copies
```

`demo_turborag.py` contains the core technical RAG demonstration.

`app.py` exposes the workflow through a Streamlit interface.

`.turborag_uploads/` is generated or used during interactive upload workflows.

---

# Engineering Principles

## Hybrid Retrieval

Dense and sparse retrieval compensate for each other's weaknesses.

Semantic similarity improves conceptual matching, while BM25 protects exact terminology and identifier retrieval.

---

## Retrieval Before Generation

Document-specific knowledge comes from retrieved evidence rather than from unconstrained model memory.

---

## Multi-Stage Ranking

The pipeline separates:

**Fast Candidate Retrieval → Precise Cross-Encoder Reranking**

to balance latency and relevance.

---

## Citation Traceability

Retrieved passages retain source metadata so generated answers can reference the evidence used for synthesis.

---

## Multilingual Retrieval

Multilingual embedding and reranking models allow the system to handle queries and documents beyond English-only workflows.

---

## Transparent Metrics

Latency and token information are exposed to make system behavior easier to inspect and optimize.

---

## Minimal Infrastructure

The current PoC intentionally uses in-memory vector similarity instead of requiring an external vector database.

This reduces setup complexity and keeps the retrieval architecture easy to inspect.

---

# Security & Data Considerations

Document parsing, chunking, embedding, BM25 retrieval, vector similarity, and reranking are performed within the application workflow.

However, selected document evidence is sent to the configured **Groq-hosted LLM** during answer generation.

Users working with confidential or regulated documents should evaluate:

- External API data policies
- Organizational privacy requirements
- Data-retention policies
- Access controls
- Document sensitivity

before using hosted LLM generation.

---

# Limitations

Adaptive Document Intelligence RAG is currently a **technical demonstrator / proof of concept**, not a production document-management platform.

Current limitations include:

- Vector embeddings are stored and searched in memory.
- No persistent vector database is used.
- Indexes are rebuilt when documents are reprocessed.
- The current supported formats are PDF, DOCX, and TXT.
- Image-only scanned documents do not have a dedicated OCR pipeline.
- Retrieval quality depends on chunking and source-document quality.
- Hybrid retrieval weights are manually configured.
- Confidence is heuristic rather than statistically calibrated.
- No formal RAG benchmark suite is currently integrated.
- The Streamlit application is a demonstration interface.
- Authentication and user authorization are not implemented.
- Production observability and tracing are not implemented.
- The system depends on external Groq availability for generation.
- Generated answers can still contain unsupported statements and should be verified against cited evidence.

These limitations are documented explicitly to distinguish the current research / engineering prototype from a production RAG platform.

---

## Roadmap

Future development can extend the project toward a more advanced document-intelligence platform.

### Retrieval

- Hierarchical parent / child retrieval
- Persistent vector indexing
- Larger-scale document collections
- Adaptive retrieval-depth selection
- Improved score calibration
- Advanced query rewriting

### Document Intelligence

- OCR for scanned documents
- Rich table extraction
- Document-structure awareness
- Multi-document reasoning
- Metadata filtering

### RAG Quality

- Automated retrieval evaluation
- Faithfulness metrics
- Answer-relevancy evaluation
- Citation-quality evaluation
- Groundedness verification
- Hallucination detection

### Architecture

- Hierarchical RAG
- Graph-enhanced retrieval
- Hybrid graph + vector reasoning
- Agentic document workflows
- Tool-based query routing

### Engineering

- Persistent vector database
- REST API
- Automated tests
- CI/CD
- Structured logging
- RAG observability
- Containerized deployment
- Authentication
- Production-ready configuration management

---

## Project Status

**Working Technical Demonstrator**

The current system implements:

- PDF / DOCX / TXT ingestion
- Page-aware document processing
- Multilingual embeddings
- Dense semantic retrieval
- BM25 retrieval
- Hybrid ranking
- Cross-Encoder reranking
- Evidence deduplication
- Grounded Groq generation
- Source citations
- Confidence heuristics
- Runtime and token metrics
- Streamlit interaction

The project is designed as a foundation for progressively more advanced **document-intelligence and adaptive RAG architectures**.

---

## Author

**Amir Mohammad Mahmoudian**

AI Engineer focused on **LLM applications, Retrieval-Augmented Generation, deep learning, applied AI, and ML systems**.

[GitHub](https://github.com/mahmmooudian) ·
[LinkedIn](https://www.linkedin.com/in/amirmohmmadmahmoudian)

---

## License

See the repository license for usage and distribution terms.

---

<div align="center">

### Retrieval × Reranking × Grounded Generation

**Building intelligent document systems that connect LLMs to verifiable evidence.**

If this project is useful to your work or research, consider giving the repository a ⭐.

</div>

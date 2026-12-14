# Testing, Validation and Performance Evaluation

**Project:** Adaptive Document Intelligence RAG

**Version:** TurboRAG v3.1

**Author:** Amir Mohammad Mahmoudian

**Status:** Reference execution documented; formal evaluation pending.

---

## 1. Evaluation Architecture

```mermaid
flowchart TD
    DATA["Evaluation Dataset"] --> TEST["Test Questions"]
    TEST --> PIPE["TurboRAG Pipeline"]

    PIPE --> RET["Retrieval Evaluation"]
    PIPE --> RANK["Reranking Evaluation"]
    PIPE --> GEN["Generation Evaluation"]
    PIPE --> PERF["Performance Evaluation"]

    RET --> RECALL["Recall@K and MRR"]
    RANK --> NDCG["NDCG@K"]
    GEN --> FAITH["Faithfulness"]
    GEN --> CITE["Citation Accuracy"]
    PERF --> LAT["Latency"]
    PERF --> TOKEN["Token Consumption"]

    RECALL --> REPORT["Evaluation Report"]
    NDCG --> REPORT
    FAITH --> REPORT
    CITE --> REPORT
    LAT --> REPORT
    TOKEN --> REPORT

    classDef primary fill:#1e3a8a,stroke:#60a5fa,color:#ffffff
    classDef metric fill:#164e63,stroke:#22d3ee,color:#ffffff
    classDef output fill:#14532d,stroke:#4ade80,color:#ffffff

    class DATA,TEST,PIPE,RET,RANK,GEN,PERF primary
    class RECALL,NDCG,FAITH,CITE,LAT,TOKEN metric
    class REPORT output
```

This diagram describes the proposed formal evaluation
architecture. The complete evaluation framework is not
currently implemented.

## 2. Validation Strategy

| Evaluation Layer | Objective | Status |
|---|---|---|
| Syntax validation | Detect invalid Python syntax | Pending fresh verification |
| Unit testing | Validate individual functions | Proposed |
| Integration testing | Validate component interactions | Proposed |
| Retrieval evaluation | Measure evidence retrieval quality | Proposed |
| Generation evaluation | Measure grounded answer quality | Proposed |
| Regression testing | Detect behavioral changes | Proposed |
| Performance evaluation | Measure latency and resource usage | Single reference run |
| Security testing | Evaluate adversarial document inputs | Proposed |

## 3. Documented Reference Execution

The existing project README documents one development
execution using `test_document.pdf`.

### Document Processing

| Metric | Reported Result |
|---|---:|
| Document pages | 14 |
| Extracted characters | 21,073 |
| Generated chunks | 25 |

### Query Latency

| Pipeline Stage | Duration | Share |
|---|---:|---:|
| Hybrid retrieval | 0.019 s | 0.46% |
| Cross-encoder reranking | 2.523 s | 60.59% |
| LLM generation | 1.615 s | 38.78% |
| Residual overhead | 0.007 s | 0.17% |
| Total query latency | 4.164 s | 100% |

The residual overhead is derived from the difference between
the reported total and the sum of the reported stage durations.

```mermaid
pie showData
    title Reference Query Latency
    "Hybrid Retrieval" : 0.019
    "Cross-Encoder Reranking" : 2.523
    "LLM Generation" : 1.615
    "Residual Overhead" : 0.007
```

### Token Consumption

| Metric | Reported Tokens |
|---|---:|
| Prompt tokens | 1355 |
| Completion tokens | 74 |
| Total tokens | 1429 |

These results are inherited from the previously documented
reference execution. They have not been independently
reproduced during this documentation revision.

## 4. Performance Bottleneck Analysis

Cross-encoder reranking accounts for approximately 60.6%
of the documented reference query latency.

This identifies reranking as a potential optimization target
for that specific execution.

Potential optimization strategies include:

- Reducing candidate depth.
- Evaluating smaller reranking models.
- Investigating model quantization.
- Measuring batch inference performance.
- Comparing CPU inference runtimes.
- Evaluating conditional reranking.

Any optimization must be evaluated against retrieval and
answer-quality metrics to avoid unacceptable quality loss.

## 5. Retrieval Evaluation Metrics

### Precision@K

Measures the proportion of relevant results among the
first K retrieved results.

$$
Precision@K=\frac{RelevantRetrieved@K}{K}
$$

### Recall@K

Measures the proportion of all relevant evidence retrieved
within the first K results.

$$
Recall@K=\frac{RelevantRetrieved@K}{TotalRelevant}
$$

### Mean Reciprocal Rank

Measures the rank of the first relevant result.

$$
MRR=\frac{1}{Q}\sum_{i=1}^{Q}\frac{1}{rank_i}
$$

Queries without relevant retrieved results contribute zero.

### Normalized Discounted Cumulative Gain

Measures ranking quality using graded relevance.

$$
DCG@K=\sum_{i=1}^{K}\frac{2^{rel_i}-1}{\log_2(i+1)}
$$

$$
NDCG@K=\frac{DCG@K}{IDCG@K}
$$

These metrics require labeled relevance judgments.
No measured retrieval scores are currently claimed.

## 6. Generation Evaluation

| Metric | Evaluation Objective |
|---|---|
| Faithfulness | Determine whether claims are supported by evidence |
| Answer relevancy | Determine whether the answer addresses the question |
| Citation precision | Measure correctness of generated citations |
| Citation recall | Measure coverage of claims requiring citations |
| Abstention accuracy | Evaluate responses to unanswerable questions |
| Unsupported claim rate | Measure claims without sufficient evidence |
| Language consistency | Evaluate response language alignment |

Citation identifier extraction alone is insufficient
to establish semantic correctness.

Human annotation or independently validated automated
evaluation is required.

## 7. Proposed Ablation Study

```mermaid
flowchart TD
    DATA["Shared Evaluation Dataset"]

    DATA --> A["Dense Only"]
    DATA --> B["BM25 Only"]
    DATA --> C["Hybrid Retrieval"]
    DATA --> D["Hybrid + Reranking"]
    DATA --> E["Hybrid + Reranking + Quality Gate"]
    DATA --> F["Full Adaptive TurboRAG"]

    A --> REPORT["Comparative Evaluation"]
    B --> REPORT
    C --> REPORT
    D --> REPORT
    E --> REPORT
    F --> REPORT
```

| Experiment | Configuration | Primary Objective |
|---|---|---|
| E01 | Dense-only retrieval | Semantic baseline |
| E02 | BM25-only retrieval | Lexical baseline |
| E03 | Hybrid retrieval | Fusion contribution |
| E04 | Hybrid and reranking | Reranker contribution |
| E05 | Quality filtering | Filtering contribution |
| E06 | Jaccard deduplication | Redundancy reduction |
| E07 | Fixed evidence allocation | Context baseline |
| E08 | Adaptive evidence allocation | Adaptive context contribution |
| E09 | Full pipeline | End-to-end quality |

All configurations should use the same documents,
questions, relevance annotations, and evaluation protocol.

These experiments are proposed and have not been completed.

## 8. Hyperparameter Sensitivity Analysis

| Parameter | Current Default | Proposed Candidates |
|---|---:|---|
| Dense retrieval weight | 0.65 | 0.25, 0.50, 0.65, 0.75 |
| Retrieval Top-K | 20 | 5, 10, 20, 30 |
| Reranking Top-K | 10 | 3, 5, 10, 15 |
| Target chunk words | 180 | 100, 180, 250 |
| Chunk overlap | 40 | 0, 20, 40, 60 |
| Deduplication threshold | 0.65 | 0.50, 0.65, 0.80 |
| Context word budget | 1200 | 400, 800, 1200, 1600 |

BM25 weight must complement the dense retrieval weight.

Experiments must preserve valid relationships between
retrieval depth, reranking depth, chunk size and overlap.

Parameter selection should use a development dataset,
with final evaluation performed on held-out questions.

## 9. Proposed Unit Test Specification

| Test ID | Component | Expected Behavior |
|---|---|---|
| UT-001 | Document parser | Reject unsupported extensions |
| UT-002 | Document parser | Reject missing files |
| UT-003 | Embedding engine | Return normalized embeddings |
| UT-004 | Hybrid retriever | Reject uninitialized indexes |
| UT-005 | Score normalization | Return zeros for constant arrays |
| UT-006 | Score normalization | Preserve empty arrays |
| UT-007 | Hybrid fusion | Reject weights whose sum differs from one |
| UT-008 | Retrieval | Bound result count by corpus size |
| UT-009 | Reranker | Handle empty candidates |
| UT-010 | Quality gate | Reject empty evidence text |
| UT-011 | Quality gate | Apply configured OR condition |
| UT-012 | Jaccard similarity | Return one for identical non-empty word sets |
| UT-013 | Jaccard similarity | Return zero for disjoint word sets |
| UT-014 | Deduplication | Preserve earlier ranked evidence |
| UT-015 | Query classifier | Identify analytical questions |
| UT-016 | Adaptive selector | Apply category-dependent limits |
| UT-017 | Context builder | Respect evidence-word budget |
| UT-018 | Context builder | Generate sequential source IDs |
| UT-019 | Citation extraction | Exclude unknown identifiers from metadata |
| UT-020 | Citation extraction | Deduplicate repeated identifiers |
| UT-021 | Confidence estimator | Return zero for empty evidence |
| UT-022 | Confidence estimator | Keep score within zero and one |
| UT-023 | Grounded generator | Avoid API calls for empty context |

These are test specifications, not executed test results.

## 10. Integration Test Specification

```mermaid
flowchart LR
    DOC["Controlled Test Document"]
    DOC --> INGEST["Ingestion"]
    INGEST --> INDEX["Indexing"]
    INDEX --> RET["Retrieval"]
    RET --> RANK["Reranking"]
    RANK --> EVIDENCE["Evidence Selection"]
    EVIDENCE --> PROMPT["Prompt Construction"]
    PROMPT --> MOCK["Mocked LLM Provider"]
    MOCK --> VERIFY["Response Assertions"]
```

Recommended integration scenarios include:

- Valid PDF document processing.
- Valid DOCX document processing.
- Valid TXT document processing.
- Persian-language questions.
- English-language questions.
- Questions without supporting evidence.
- Multiple consecutive questions.
- Repeated and unknown source identifiers.
- Provider errors.
- Empty provider responses.

Mocked model and provider interfaces should be used where
appropriate to avoid unnecessary network calls and model
downloads during automated testing.

## 11. Security Validation Plan

| Scenario | Expected Evaluation |
|---|---|
| Embedded document instructions | Measure prompt-injection susceptibility |
| Fabricated citation identifiers | Inspect citation resolution behavior |
| Unanswerable questions | Measure appropriate abstention |
| Sensitive document content | Review external transmission boundaries |
| Missing credentials | Verify controlled failure behavior |
| Unsupported file formats | Verify explicit rejection |
| Malformed document | Verify error handling |
| Provider failure | Verify interactive session recovery |

These scenarios define future testing requirements.
They do not establish security guarantees.

## 12. Performance Benchmark Protocol

Future reproducible benchmarks should record:

- Python version.
- Dependency versions.
- CPU and available memory.
- Embedding and reranker model identifiers.
- Corpus size and chunk count.
- Query category.
- Candidate counts at every stage.
- Cold-start and warm-session latency.
- Median latency.
- P95 latency.
- Peak memory consumption.
- Prompt and completion token usage.

External provider latency should be reported separately
from local retrieval and reranking costs.

## 13. Confidence Calibration

The current confidence estimator is heuristic.

A future calibration study should compare confidence
scores against independently labeled answer correctness.

Recommended analyses:

- Reliability diagrams.
- Expected Calibration Error.
- Brier score.
- Accuracy by confidence interval.
- Selective prediction and abstention curves.

The current score must not be represented as a calibrated
probability of correctness.

## 14. Reproducibility Limitations

- Dependencies are not version-pinned.
- The reference execution is not a formal benchmark.
- No automated evaluation suite is currently established.
- Hardware and model-cache conditions affect latency.
- Hosted LLM behavior may change.
- Temperature zero does not guarantee reproducibility.
- The active runtime is the standalone CLI demonstrator.

## 15. Validation Conclusion

The current implementation provides an inspectable
technical demonstration of hybrid retrieval,
cross-encoder reranking, adaptive evidence allocation,
and citation-oriented generation.

Formal quality, scalability, robustness, calibration,
and security claims require additional controlled experiments.

---

[Return to README](../README.md) |
[System Architecture](architecture.md) |
[Data Flow](data-flow.md) |
[Engineering Decisions](design-decisions.md)

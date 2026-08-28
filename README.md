# MIND Two-Stage Recommender

A new-grad-scale implementation of the architecture used by modern feed and news recommenders: a learned retriever narrows a catalog to candidates, then a separate neural ranker optimizes their final order. The project trains on Microsoft's public MIND-small news recommendation dataset and serves recommendations through a measured API rather than stopping at an offline notebook.

## Why this project exists

Recommendation quality and serving performance are coupled. Exact scoring across every item is expensive, while approximate retrieval alone leaves useful interaction signals on the table. This system makes that tradeoff explicit:

1. A 128-dimensional PyTorch two-tower model represents users from clicked-news histories and represents articles from title, category, and subcategory features.
2. A FAISS HNSW index retrieves the top 100 candidates with approximate nearest-neighbor search.
3. A residual DNN re-ranker combines user and item embeddings, elementwise interactions, retrieval similarity, category affinity, and popularity.
4. FastAPI serves the ranked results with bounded user-embedding caching, batched candidate scoring, and per-stage latency instrumentation.

This is intentionally a single-node learning system. It demonstrates end-to-end modeling, evaluation, indexing, and inference without claiming distributed training or production traffic.

## Reproduced results

The checked-in configuration uses seed 42, a 65,238-article catalog, 58,684 retrieval training pairs, and 128-dimensional embeddings. The ranker is refreshed on 2,000 later impressions, its residual blend is selected on the next 500, and all final relevance metrics use 2,437 valid impressions from an untouched 2,500-impression test slice.

| Stage | Reproduced result |
| --- | ---: |
| Retrieval Recall@50 | 0.00548, or 4.9x the 0.00113 popularity baseline |
| HNSW Recall@50 versus exact search | 99.49% over 1,000 queries |
| Two-tower NDCG@10 | 0.3820 |
| Residual DNN NDCG@10 | 0.4206, a 10.1% relative lift |
| Ranker AUC | 0.691 |
| Local end-to-end serving | 0.93 ms p50, 1.17 ms p95, 1.30 ms p99 |
| Sequential local throughput | 1,038 requests/second |

Serving numbers come from 1,000 sequential M1 Pro inference calls after a 50-request warmup, with 100 retrieved candidates per request and mixed cache hits and misses. They include user encoding, ANN retrieval, batched re-ranking, and response construction, but exclude network transport. Checked-in machine-readable results live in `reports/evaluation.json` and `reports/serving_benchmark.json`; reproduction also writes them under `artifacts/`.

## Reproduce it

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
make download
make train
make test
make benchmark
make serve
```

Example request:

```bash
curl -X POST http://localhost:8000/v1/recommend \
  -H 'content-type: application/json' \
  -d '{"history":["N55528","N19639","N61837"],"k":10}'
```

The response contains article IDs, titles, categories, re-ranking scores, cache state, and user-encoding, ANN, re-ranking, and total latency.

## Evaluation contract

`python -m mind_recsys.pipeline` writes all resume-relevant results to `artifacts/evaluation.json`:

- global candidate Retrieval Recall@50 and Recall@100 against a popularity baseline;
- HNSW Recall@50 against exact inner-product search and batched query latency;
- impression-level NDCG@5, NDCG@10, MRR, and global AUC for the ranker;
- the number of training pairs/examples, catalog size, fixed seed, device, and software versions.

`scripts/benchmark_api.py` performs a 50-request warmup followed by 1,000 sequential in-process serving calls. It reports p50, p95, p99, throughput, hardware, candidate count, concurrency, and cache state. FAISS runs in a small worker process on macOS so its OpenMP runtime remains isolated from PyTorch. These are laptop benchmarks, not production claims.

## Repository map

```text
src/mind_recsys/
  data.py       MIND parsing and reproducible feature encoding
  models.py     two-tower retriever and neural ranker
  ann_worker.py isolated FAISS HNSW build, search, and quality worker
  ann_client.py long-lived serving client for the ANN worker
  metrics.py    Recall@K, MRR, NDCG, and latency summaries
  pipeline.py   training, offline evaluation, and artifact export
  serving.py    cached two-stage inference engine
  api.py        typed FastAPI contract and structured latency logs
tests/          data, model, index, metric, and API contract tests
```

## Data

[MIND](https://msnews.github.io/) is released by Microsoft for research. Dataset archives and generated model artifacts are excluded from Git. Review the dataset's terms before redistributing it.

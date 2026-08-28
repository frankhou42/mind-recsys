from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np


def build(catalog_path: Path, index_path: Path, m: int, ef_construction: int, ef_search: int) -> None:
    catalog = np.load(catalog_path).astype(np.float32)
    index = faiss.IndexHNSWFlat(catalog.shape[1], m)
    index.hnsw.efConstruction = ef_construction
    index.hnsw.efSearch = ef_search
    index.add(catalog)
    faiss.write_index(index, str(index_path))


def search(index_path: Path, queries_path: Path, output_path: Path, k: int) -> None:
    index = faiss.read_index(str(index_path))
    queries = np.load(queries_path).astype(np.float32)
    distances, neighbors = index.search(queries, k)
    np.savez_compressed(output_path, distances=distances, neighbors=neighbors)


def quality(catalog_path: Path, index_path: Path, output_path: Path, seed: int) -> None:
    catalog = np.load(catalog_path).astype(np.float32)
    index = faiss.read_index(str(index_path))
    rng = np.random.default_rng(seed)
    sample_size = min(1000, len(catalog))
    queries = catalog[rng.choice(len(catalog), size=sample_size, replace=False)]
    k = min(50, len(catalog))
    exact = faiss.IndexFlatL2(catalog.shape[1])
    exact.add(catalog)
    start = time.perf_counter()
    _, approximate_ids = index.search(queries, k)
    elapsed = time.perf_counter() - start
    _, exact_ids = exact.search(queries, k)
    overlap = [len(set(a) & set(e)) / k for a, e in zip(approximate_ids, exact_ids)]
    output_path.write_text(
        json.dumps(
            {
                "recall_at_50_vs_exact": float(np.mean(overlap)),
                "queries": sample_size,
                "mean_query_ms": elapsed * 1000 / sample_size,
                "qps_single_batch": sample_size / elapsed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def serve(index_path: Path) -> None:
    index = faiss.read_index(str(index_path))
    for line in sys.stdin:
        request = json.loads(line)
        query = np.asarray(request["query"], dtype=np.float32)[None, :]
        distances, neighbors = index.search(query, int(request["k"]))
        print(json.dumps({"distances": distances[0].tolist(), "neighbors": neighbors[0].tolist()}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("catalog", type=Path)
    build_parser.add_argument("index", type=Path)
    build_parser.add_argument("--m", type=int, default=32)
    build_parser.add_argument("--ef-construction", type=int, default=80)
    build_parser.add_argument("--ef-search", type=int, default=64)
    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("index", type=Path)
    search_parser.add_argument("queries", type=Path)
    search_parser.add_argument("output", type=Path)
    search_parser.add_argument("--k", type=int, required=True)
    quality_parser = subparsers.add_parser("quality")
    quality_parser.add_argument("catalog", type=Path)
    quality_parser.add_argument("index", type=Path)
    quality_parser.add_argument("output", type=Path)
    quality_parser.add_argument("--seed", type=int, default=42)
    serve_parser = subparsers.add_parser("serve")
    serve_parser.add_argument("index", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.catalog, args.index, args.m, args.ef_construction, args.ef_search)
    elif args.command == "search":
        search(args.index, args.queries, args.output, args.k)
    elif args.command == "quality":
        quality(args.catalog, args.index, args.output, args.seed)
    else:
        serve(args.index)


if __name__ == "__main__":
    main()


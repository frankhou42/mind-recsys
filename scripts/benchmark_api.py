from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

project = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project / "src"))

from mind_recsys.data import load_behaviors, load_reczoo_behaviors  # noqa: E402
from mind_recsys.metrics import latency_summary  # noqa: E402
from mind_recsys.serving import RecommendationEngine  # noqa: E402


def run(requests: int, artifacts: Path, behaviors_path: Path) -> dict:
    engine = RecommendationEngine(artifacts)
    if behaviors_path.suffix == ".zip":
        rows = load_reczoo_behaviors(behaviors_path, "dev", limit=5000)
    else:
        rows = load_behaviors(behaviors_path)
    histories = [row.history for row in rows if row.history]
    rng = np.random.default_rng(42)
    selected = [histories[index] for index in rng.integers(0, len(histories), size=requests)]
    for history in selected[:50]:
        engine.recommend(history, 10)
    samples = []
    stage_samples = {"user_encoding": [], "ann_retrieval": [], "reranking": []}
    start = time.perf_counter()
    for history in selected:
        response = engine.recommend(history, 10)
        samples.append(response["latency_ms"]["total"])
        for stage in stage_samples:
            stage_samples[stage].append(response["latency_ms"][stage])
    elapsed = time.perf_counter() - start
    return {
        "requests": requests,
        "concurrency": 1,
        "cache_state": "50-request warmup, mixed hit and miss histories",
        "candidate_count": 100,
        "end_to_end": latency_summary(samples),
        "stages": {stage: latency_summary(values) for stage, values in stage_samples.items()},
        "throughput_qps": requests / elapsed,
        "hardware": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--artifacts", type=Path, default=project / "artifacts")
    default_archive = project / "data" / "MIND_small_x1.zip"
    parser.add_argument("--behaviors", type=Path, default=default_archive)
    args = parser.parse_args()
    report = run(args.requests, args.artifacts, args.behaviors)
    output = args.artifacts / "serving_benchmark.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

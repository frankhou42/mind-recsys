from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from .ann_client import FaissProcessIndex
from .data import FeatureStore
from .models import NewsEncoder, Ranker, TwoTower


class LRUCache:
    def __init__(self, capacity: int = 1024):
        self.capacity = capacity
        self.values: OrderedDict[tuple[str, ...], np.ndarray] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: tuple[str, ...]) -> np.ndarray | None:
        with self.lock:
            value = self.values.get(key)
            if value is not None:
                self.values.move_to_end(key)
            return value

    def put(self, key: tuple[str, ...], value: np.ndarray) -> None:
        with self.lock:
            self.values[key] = value
            self.values.move_to_end(key)
            while len(self.values) > self.capacity:
                self.values.popitem(last=False)


class RecommendationEngine:
    def __init__(self, artifacts: Path, cache_capacity: int = 1024):
        self.artifacts = artifacts
        self.config = json.loads((artifacts / "config.json").read_text())
        self.store = FeatureStore.load(artifacts)
        encoder = NewsEncoder(
            len(self.store.word_to_id),
            len(self.store.category_to_id),
            len(self.store.subcategory_to_id),
            self.config["embedding_dim"],
        )
        self.retriever = TwoTower(encoder)
        self.retriever.load_state_dict(torch.load(artifacts / "two_tower.pt", map_location="cpu", weights_only=True))
        self.retriever.eval()
        self.ranker = Ranker(self.config["embedding_dim"])
        self.ranker.load_state_dict(torch.load(artifacts / "ranker.pt", map_location="cpu", weights_only=True))
        self.ranker.residual_weight = self.config.get("ranker_residual_weight", 1.0)
        self.ranker.eval()
        self.catalog = np.load(artifacts / "catalog_embeddings.npy")
        self.popularity = np.load(artifacts / "popularity.npy")
        self.index = FaissProcessIndex(artifacts / "catalog_hnsw.faiss")
        self.cache = LRUCache(cache_capacity)

    @torch.inference_mode()
    def encode_user(self, history: tuple[str, ...]) -> tuple[np.ndarray, bool]:
        valid = tuple(item for item in history[-self.config["max_history"] :] if item in self.store.news_to_index)
        cached = self.cache.get(valid)
        if cached is not None:
            return cached, True
        if not valid:
            raise ValueError("history must contain at least one known news ID")
        indices = [self.store.news_to_index[item] for item in valid]
        history_embeddings = torch.from_numpy(self.catalog[indices][None, :, :])
        mask = torch.ones((1, len(indices)))
        user = self.retriever.encode_users(history_embeddings, mask).numpy()[0]
        self.cache.put(valid, user)
        return user, False

    @torch.inference_mode()
    def recommend(self, history: tuple[str, ...], k: int = 10, candidates: int = 100) -> dict:
        total_start = time.perf_counter_ns()
        encode_start = time.perf_counter_ns()
        user, cache_hit = self.encode_user(history)
        encode_ms = (time.perf_counter_ns() - encode_start) / 1e6

        retrieval_start = time.perf_counter_ns()
        _, indices = self.index.search(user, min(candidates, len(self.store.news_ids)))
        retrieval_ms = (time.perf_counter_ns() - retrieval_start) / 1e6

        ranking_start = time.perf_counter_ns()
        users = torch.from_numpy(np.repeat(user[None, :], len(indices), axis=0))
        items = torch.from_numpy(self.catalog[indices])
        history_categories = self.store.categories[
            [self.store.news_to_index[item] for item in history if item in self.store.news_to_index]
        ]
        matches = torch.tensor(
            [float(np.mean(history_categories == self.store.categories[index])) for index in indices]
        )
        popularities = torch.tensor([math.log1p(float(self.popularity[index])) for index in indices])
        scores = self.ranker(users, items, matches, popularities).numpy()
        order = np.argsort(-scores)[:k]
        ranking_ms = (time.perf_counter_ns() - ranking_start) / 1e6
        results = []
        for position in order:
            index = int(indices[position])
            item = self.store.news[self.store.news_ids[index]]
            results.append(
                {
                    "news_id": item.news_id,
                    "title": item.title,
                    "category": item.category,
                    "score": float(scores[position]),
                }
            )
        total_ms = (time.perf_counter_ns() - total_start) / 1e6
        return {
            "recommendations": results,
            "latency_ms": {
                "user_encoding": encode_ms,
                "ann_retrieval": retrieval_ms,
                "reranking": ranking_ms,
                "total": total_ms,
            },
            "cache_hit": cache_hit,
            "candidate_count": len(indices),
        }

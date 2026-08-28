from __future__ import annotations

import json
import csv
import io
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class News:
    news_id: str
    category: str
    subcategory: str
    title: str


@dataclass(frozen=True)
class Impression:
    impression_id: str
    user_id: str
    history: tuple[str, ...]
    candidates: tuple[str, ...]
    labels: tuple[int, ...]


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def load_news(path: Path) -> dict[str, News]:
    news: dict[str, News] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 4:
                continue
            item = News(fields[0], fields[1], fields[2], fields[3])
            news[item.news_id] = item
    return news


def load_behaviors(path: Path, limit: int | None = None) -> list[Impression]:
    rows: list[Impression] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 5:
                continue
            history = tuple(fields[3].split()) if fields[3] else ()
            candidates, labels = [], []
            for entry in fields[4].split():
                news_id, label = entry.rsplit("-", 1)
                candidates.append(news_id)
                labels.append(int(label))
            rows.append(Impression(fields[0], fields[1], history, tuple(candidates), tuple(labels)))
            if limit and len(rows) >= limit:
                break
    return rows


def load_reczoo_news(archive: Path) -> dict[str, News]:
    news: dict[str, News] = {}
    with zipfile.ZipFile(archive) as zipped, zipped.open("news_corpus.tsv") as raw:
        reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"), delimiter="\t")
        for row in reader:
            item = News(row["news_id"], row["cat"], row["sub_cat"], row["title"])
            news[item.news_id] = item
    return news


def load_reczoo_behaviors(archive: Path, split: str, limit: int | None = None) -> list[Impression]:
    filename = "train.csv" if split == "train" else "valid.csv"
    impressions: list[Impression] = []
    with zipfile.ZipFile(archive) as zipped, zipped.open(filename) as raw:
        reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"))
        current_id: str | None = None
        user_id = ""
        history: tuple[str, ...] = ()
        candidates: list[str] = []
        labels: list[int] = []
        for row in reader:
            impression_id = row["imp_id"]
            if current_id is not None and impression_id != current_id:
                impressions.append(Impression(current_id, user_id, history, tuple(candidates), tuple(labels)))
                if limit and len(impressions) >= limit:
                    break
                candidates, labels = [], []
            if impression_id != current_id:
                current_id = impression_id
                user_id = row["user_id"]
                history = tuple(filter(None, row["news_his"].split("^")))
            candidates.append(row["news_id"])
            labels.append(int(row["click"]))
        else:
            if current_id is not None and (not limit or len(impressions) < limit):
                impressions.append(Impression(current_id, user_id, history, tuple(candidates), tuple(labels)))
    return impressions


class FeatureStore:
    def __init__(self, max_title_tokens: int = 20):
        self.max_title_tokens = max_title_tokens
        self.word_to_id = {"<pad>": 0, "<unk>": 1}
        self.category_to_id = {"<unk>": 0}
        self.subcategory_to_id = {"<unk>": 0}
        self.news_ids: list[str] = []
        self.news_to_index: dict[str, int] = {}
        self.titles = np.empty((0, max_title_tokens), dtype=np.int64)
        self.categories = np.empty(0, dtype=np.int64)
        self.subcategories = np.empty(0, dtype=np.int64)
        self.news: dict[str, News] = {}

    def fit(
        self,
        news: dict[str, News],
        min_frequency: int = 2,
        max_vocab_size: int = 50000,
    ) -> "FeatureStore":
        self.news = news
        counts = Counter(token for item in news.values() for token in tokenize(item.title))
        vocabulary = [token for token, count in counts.most_common(max_vocab_size) if count >= min_frequency]
        self.word_to_id.update({token: index + 2 for index, token in enumerate(vocabulary)})
        categories = sorted({item.category for item in news.values()})
        subcategories = sorted({item.subcategory for item in news.values()})
        self.category_to_id.update({value: i + 1 for i, value in enumerate(categories)})
        self.subcategory_to_id.update({value: i + 1 for i, value in enumerate(subcategories)})
        self.news_ids = sorted(news)
        self.news_to_index = {news_id: index for index, news_id in enumerate(self.news_ids)}
        self.titles = np.zeros((len(self.news_ids), self.max_title_tokens), dtype=np.int64)
        self.categories = np.zeros(len(self.news_ids), dtype=np.int64)
        self.subcategories = np.zeros(len(self.news_ids), dtype=np.int64)
        for index, news_id in enumerate(self.news_ids):
            item = news[news_id]
            tokens = [self.word_to_id.get(token, 1) for token in tokenize(item.title)[: self.max_title_tokens]]
            self.titles[index, : len(tokens)] = tokens
            self.categories[index] = self.category_to_id[item.category]
            self.subcategories[index] = self.subcategory_to_id[item.subcategory]
        return self

    def history_indices(self, history: Iterable[str], max_history: int) -> list[int]:
        return [self.news_to_index[item] for item in list(history)[-max_history:] if item in self.news_to_index]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            directory / "features.npz",
            titles=self.titles,
            categories=self.categories,
            subcategories=self.subcategories,
        )
        metadata = {
            "max_title_tokens": self.max_title_tokens,
            "word_to_id": self.word_to_id,
            "category_to_id": self.category_to_id,
            "subcategory_to_id": self.subcategory_to_id,
            "news_ids": self.news_ids,
            "news": {key: item.__dict__ for key, item in self.news.items()},
        }
        (directory / "features.json").write_text(json.dumps(metadata), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "FeatureStore":
        metadata = json.loads((directory / "features.json").read_text(encoding="utf-8"))
        store = cls(metadata["max_title_tokens"])
        store.word_to_id = metadata["word_to_id"]
        store.category_to_id = metadata["category_to_id"]
        store.subcategory_to_id = metadata["subcategory_to_id"]
        store.news_ids = metadata["news_ids"]
        store.news_to_index = {news_id: index for index, news_id in enumerate(store.news_ids)}
        store.news = {key: News(**value) for key, value in metadata["news"].items()}
        arrays = np.load(directory / "features.npz")
        store.titles = arrays["titles"]
        store.categories = arrays["categories"]
        store.subcategories = arrays["subcategories"]
        return store

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from .data import (
    FeatureStore,
    Impression,
    load_behaviors,
    load_news,
    load_reczoo_behaviors,
    load_reczoo_news,
)
from .metrics import mrr, ndcg_at_k, recall_at_k
from .models import NewsEncoder, Ranker, TwoTower


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device_for_training() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def news_tensors(store: FeatureStore, indices: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, ...]:
    safe = indices.clamp_min(0).cpu().numpy()
    return (
        torch.as_tensor(store.titles[safe], device=device),
        torch.as_tensor(store.categories[safe], device=device),
        torch.as_tensor(store.subcategories[safe], device=device),
    )


def encode_histories_train(
    model: TwoTower, store: FeatureStore, histories: list[list[int]], max_history: int, device: torch.device
) -> torch.Tensor:
    padded = torch.full((len(histories), max_history), -1, dtype=torch.long)
    for row, history in enumerate(histories):
        selected = history[-max_history:]
        if selected:
            padded[row, : len(selected)] = torch.tensor(selected)
    mask = padded.ge(0).to(device=device, dtype=torch.float32)
    titles, categories, subcategories = news_tensors(store, padded, device)
    shape = titles.shape
    item_embeddings = model.news_encoder(
        titles.view(-1, shape[-1]), categories.view(-1), subcategories.view(-1)
    ).view(shape[0], shape[1], -1)
    return model.encode_users(item_embeddings, mask)


def build_retrieval_pairs(
    behaviors: list[Impression], store: FeatureStore, limit: int, max_history: int, rng: random.Random
) -> list[tuple[list[int], int]]:
    pairs: list[tuple[list[int], int]] = []
    for impression in behaviors:
        history = store.history_indices(impression.history, max_history)
        if not history:
            continue
        for candidate, label in zip(impression.candidates, impression.labels):
            if label and candidate in store.news_to_index:
                pairs.append((history, store.news_to_index[candidate]))
    rng.shuffle(pairs)
    return pairs[:limit]


def train_retriever(
    config: dict, store: FeatureStore, train_behaviors: list[Impression], device: torch.device
) -> tuple[TwoTower, list[float], int]:
    encoder = NewsEncoder(
        len(store.word_to_id), len(store.category_to_id), len(store.subcategory_to_id), config["embedding_dim"]
    )
    model = TwoTower(encoder).to(device)
    pairs = build_retrieval_pairs(
        train_behaviors,
        store,
        config["retrieval_train_pairs"],
        config["max_history"],
        random.Random(config["seed"]),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["retrieval_learning_rate"], weight_decay=1e-5)
    losses: list[float] = []
    batch_size = config["retrieval_batch_size"]
    for epoch in range(config["retrieval_epochs"]):
        random.Random(config["seed"] + epoch).shuffle(pairs)
        model.train()
        running = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            if len(batch) < 2:
                continue
            users = encode_histories_train(
                model, store, [history for history, _ in batch], config["max_history"], device
            )
            targets = torch.tensor([target for _, target in batch], dtype=torch.long)
            titles, categories, subcategories = news_tensors(store, targets, device)
            items = model.news_encoder(titles, categories, subcategories)
            loss = model.contrastive_loss(users, items)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running.append(float(loss.detach().cpu()))
        epoch_loss = float(np.mean(running))
        losses.append(epoch_loss)
        print(f"retrieval epoch={epoch + 1} loss={epoch_loss:.4f}", flush=True)
    return model, losses, len(pairs)


@torch.inference_mode()
def encode_catalog(model: TwoTower, store: FeatureStore, device: torch.device, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    outputs = []
    for start in range(0, len(store.news_ids), batch_size):
        indices = torch.arange(start, min(start + batch_size, len(store.news_ids)))
        tensors = news_tensors(store, indices, device)
        outputs.append(model.news_encoder(*tensors).cpu().numpy())
    return np.ascontiguousarray(np.concatenate(outputs), dtype=np.float32)


@torch.inference_mode()
def encode_user_from_catalog(
    model: TwoTower, store: FeatureStore, catalog: np.ndarray, history: tuple[str, ...], max_history: int, device: torch.device
) -> np.ndarray | None:
    indices = store.history_indices(history, max_history)
    if not indices:
        return None
    history_tensor = torch.as_tensor(catalog[indices][None, :, :], device=device)
    mask = torch.ones((1, len(indices)), device=device)
    return model.encode_users(history_tensor, mask).cpu().numpy()[0]


def popularity_counts(behaviors: list[Impression]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in behaviors:
        counts.update(row.history)
        counts.update(candidate for candidate, label in zip(row.candidates, row.labels) if label)
    return counts


def evaluate_retrieval(
    model: TwoTower,
    store: FeatureStore,
    catalog: np.ndarray,
    behaviors: list[Impression],
    popularity: Counter[str],
    config: dict,
    device: torch.device,
    index_path: Path,
) -> dict:
    popular = [item for item, _ in popularity.most_common() if item in store.news_to_index]
    scores = {f"recall@{k}": [] for k in config["retrieval_k"]}
    baselines = {f"recall@{k}": [] for k in config["retrieval_k"]}
    users: list[np.ndarray] = []
    relevant_sets: list[set[str]] = []
    for row in behaviors:
        relevant = {candidate for candidate, label in zip(row.candidates, row.labels) if label}
        user = encode_user_from_catalog(model, store, catalog, row.history, config["max_history"], device)
        if user is not None and relevant:
            users.append(user)
            relevant_sets.append(relevant)
        if len(users) >= config["evaluation_impressions"]:
            break
    neighbors = ann_search(index_path, np.asarray(users), max(config["retrieval_k"]))
    for neighbor_ids, relevant in zip(neighbors, relevant_sets):
        ranked = [store.news_ids[index] for index in neighbor_ids]
        for k in config["retrieval_k"]:
            scores[f"recall@{k}"].append(recall_at_k(ranked, relevant, k))
            baselines[f"recall@{k}"].append(recall_at_k(popular, relevant, k))
    result = {key: float(np.mean(values)) for key, values in scores.items()}
    result["popularity_baseline"] = {key: float(np.mean(values)) for key, values in baselines.items()}
    result["evaluated_impressions"] = len(users)
    return result


def build_ann(catalog_path: Path, index_path: Path, config: dict) -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mind_recsys.ann_worker",
            "build",
            str(catalog_path),
            str(index_path),
            "--m",
            str(config["hnsw_m"]),
            "--ef-construction",
            str(config["hnsw_ef_construction"]),
            "--ef-search",
            str(config["hnsw_ef_search"]),
        ],
        check=True,
    )


def ann_search(index_path: Path, queries: np.ndarray, k: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        queries_path = temp / "queries.npy"
        output_path = temp / "neighbors.npz"
        np.save(queries_path, queries)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mind_recsys.ann_worker",
                "search",
                str(index_path),
                str(queries_path),
                str(output_path),
                "--k",
                str(k),
            ],
            check=True,
        )
        return np.load(output_path)["neighbors"]


def hnsw_quality(catalog_path: Path, index_path: Path, seed: int) -> dict:
    with tempfile.TemporaryDirectory() as directory:
        output_path = Path(directory) / "quality.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mind_recsys.ann_worker",
                "quality",
                str(catalog_path),
                str(index_path),
                str(output_path),
                "--seed",
                str(seed),
            ],
            check=True,
        )
        return json.loads(output_path.read_text())


def category_match(store: FeatureStore, history: tuple[str, ...], item_index: int) -> float:
    history_indices = store.history_indices(history, 30)
    if not history_indices:
        return 0.0
    category = store.categories[item_index]
    return float(np.mean(store.categories[history_indices] == category))


def ranker_batches(
    behaviors: list[Impression],
    store: FeatureStore,
    model: TwoTower,
    catalog: np.ndarray,
    popularity: Counter[str],
    config: dict,
    device: torch.device,
    shuffle: bool,
):
    rows = behaviors[: config["ranker_train_impressions"]]
    order = list(range(len(rows)))
    if shuffle:
        random.shuffle(order)
    features: list[tuple[np.ndarray, int, float, float, float, int]] = []
    for row_index in order:
        row = rows[row_index]
        user = encode_user_from_catalog(model, store, catalog, row.history, config["max_history"], device)
        if user is None:
            continue
        entries = list(zip(row.candidates, row.labels))
        positives = [entry for entry in entries if entry[1]]
        negatives = [entry for entry in entries if not entry[1]]
        random.shuffle(negatives)
        selected = positives + negatives[: max(0, config["ranker_max_candidates"] - len(positives))]
        for news_id, label in selected:
            if news_id not in store.news_to_index:
                continue
            index = store.news_to_index[news_id]
            features.append(
                (
                    user,
                    index,
                    category_match(store, row.history, index),
                    math.log1p(popularity[news_id]),
                    float(label),
                    row_index,
                )
            )
            if len(features) >= config["ranker_batch_size"]:
                yield features
                features = []
    if features:
        yield features


def train_ranker(
    config: dict,
    behaviors: list[Impression],
    store: FeatureStore,
    model: TwoTower,
    catalog: np.ndarray,
    popularity: Counter[str],
    device: torch.device,
) -> tuple[Ranker, list[float], int]:
    ranker = Ranker(config["embedding_dim"]).to(device)
    optimizer = torch.optim.AdamW(ranker.parameters(), lr=config["ranker_learning_rate"], weight_decay=1e-5)
    positive = sum(sum(row.labels) for row in behaviors[: config["ranker_train_impressions"]])
    total = sum(min(len(row.labels), config["ranker_max_candidates"]) for row in behaviors[: config["ranker_train_impressions"]])
    pos_weight = torch.tensor(max(1.0, (total - positive) / max(positive, 1)), device=device)
    losses = []
    examples = 0
    for epoch in range(config["ranker_epochs"]):
        ranker.train()
        running = []
        epoch_examples = 0
        for batch in ranker_batches(behaviors, store, model, catalog, popularity, config, device, shuffle=True):
            users = torch.as_tensor(np.asarray([entry[0] for entry in batch]), device=device)
            indices = np.asarray([entry[1] for entry in batch])
            items = torch.as_tensor(catalog[indices], device=device)
            matches = torch.tensor([entry[2] for entry in batch], device=device)
            popularities = torch.tensor([entry[3] for entry in batch], device=device)
            labels = torch.tensor([entry[4] for entry in batch], device=device)
            groups = torch.tensor([entry[5] for entry in batch], device=device)
            logits = ranker(users, items, matches, popularities)
            click_loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
            pairwise_losses = []
            for group in groups.unique():
                group_scores = logits[groups == group]
                group_labels = labels[groups == group]
                positives = group_scores[group_labels == 1]
                negatives = group_scores[group_labels == 0]
                if len(positives) and len(negatives):
                    pairwise_losses.append(F.softplus(-(positives[:, None] - negatives[None, :])).mean())
            pairwise_loss = torch.stack(pairwise_losses).mean() if pairwise_losses else click_loss.new_zeros(())
            loss = click_loss + 0.5 * pairwise_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running.append(float(loss.detach().cpu()))
            epoch_examples += len(batch)
        examples = epoch_examples
        losses.append(float(np.mean(running)))
        print(f"ranker epoch={epoch + 1} loss={losses[-1]:.4f} examples={examples}", flush=True)
    return ranker, losses, examples


@torch.inference_mode()
def tune_residual_weight(
    ranker: Ranker,
    model: TwoTower,
    store: FeatureStore,
    catalog: np.ndarray,
    behaviors: list[Impression],
    popularity: Counter[str],
    config: dict,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    ranker.eval()
    weights = [-0.25, -0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]
    scores_by_weight = {weight: [] for weight in weights}
    start = config["ranker_train_impressions"]
    stop = min(start + 5000, len(behaviors))
    evaluated = 0
    for row in behaviors[start:stop]:
        user = encode_user_from_catalog(model, store, catalog, row.history, config["max_history"], device)
        valid = [(candidate, label) for candidate, label in zip(row.candidates, row.labels) if candidate in store.news_to_index]
        if user is None or not valid or not any(label for _, label in valid) or all(label for _, label in valid):
            continue
        indices = np.asarray([store.news_to_index[candidate] for candidate, _ in valid])
        labels = np.asarray([label for _, label in valid])
        users = torch.as_tensor(np.repeat(user[None, :], len(valid), axis=0), device=device)
        items = torch.as_tensor(catalog[indices], device=device)
        matches = torch.tensor([category_match(store, row.history, index) for index in indices], device=device)
        popularities = torch.tensor([math.log1p(popularity[store.news_ids[index]]) for index in indices], device=device)
        features = ranker.features(users, items, matches, popularities)
        residual = ranker.network(features).squeeze(-1).cpu().numpy()
        base = 5.0 * (catalog[indices] @ user)
        for weight in weights:
            ranked_labels = labels[np.argsort(-(base + weight * residual))].tolist()
            scores_by_weight[weight].append(ndcg_at_k(ranked_labels, 10))
        evaluated += 1
    means = {str(weight): float(np.mean(scores)) for weight, scores in scores_by_weight.items()}
    selected = max(weights, key=lambda weight: means[str(weight)])
    print(f"ranker residual_weight={selected} calibration_ndcg@10={means[str(selected)]:.4f} impressions={evaluated}", flush=True)
    return selected, means


@torch.inference_mode()
def evaluate_ranker(
    ranker: Ranker,
    model: TwoTower,
    store: FeatureStore,
    catalog: np.ndarray,
    behaviors: list[Impression],
    popularity: Counter[str],
    config: dict,
    device: torch.device,
) -> dict:
    ranker.eval()
    metrics = {"two_tower_ndcg@5": [], "two_tower_ndcg@10": [], "ranker_ndcg@5": [], "ranker_ndcg@10": [], "ranker_mrr": []}
    all_labels, all_scores = [], []
    evaluated = 0
    for row in behaviors:
        user = encode_user_from_catalog(model, store, catalog, row.history, config["max_history"], device)
        valid = [(candidate, label) for candidate, label in zip(row.candidates, row.labels) if candidate in store.news_to_index]
        if user is None or not valid or not any(label for _, label in valid) or all(label for _, label in valid):
            continue
        indices = np.asarray([store.news_to_index[candidate] for candidate, _ in valid])
        labels = np.asarray([label for _, label in valid])
        users = torch.as_tensor(np.repeat(user[None, :], len(valid), axis=0), device=device)
        items = torch.as_tensor(catalog[indices], device=device)
        matches = torch.tensor([category_match(store, row.history, index) for index in indices], device=device)
        popularities = torch.tensor([math.log1p(popularity[store.news_ids[index]]) for index in indices], device=device)
        rank_scores = ranker(users, items, matches, popularities).cpu().numpy()
        retrieval_scores = catalog[indices] @ user
        base_labels = labels[np.argsort(-retrieval_scores)].tolist()
        ranked_labels = labels[np.argsort(-rank_scores)].tolist()
        metrics["two_tower_ndcg@5"].append(ndcg_at_k(base_labels, 5))
        metrics["two_tower_ndcg@10"].append(ndcg_at_k(base_labels, 10))
        metrics["ranker_ndcg@5"].append(ndcg_at_k(ranked_labels, 5))
        metrics["ranker_ndcg@10"].append(ndcg_at_k(ranked_labels, 10))
        metrics["ranker_mrr"].append(mrr(ranked_labels))
        all_labels.extend(labels.tolist())
        all_scores.extend(rank_scores.tolist())
        evaluated += 1
        if evaluated >= config["evaluation_impressions"]:
            break
    result = {key: float(np.mean(value)) for key, value in metrics.items()}
    result["ranker_auc"] = float(roc_auc_score(all_labels, all_scores))
    result["evaluated_impressions"] = evaluated
    result["ndcg@10_relative_lift"] = result["ranker_ndcg@10"] / result["two_tower_ndcg@10"] - 1
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/mind_small.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    seed_everything(config["seed"])
    device = device_for_training()
    print(f"device={device}", flush=True)

    reczoo_archive = args.data_dir / "MIND_small_x1.zip"
    if reczoo_archive.exists():
        all_news = load_reczoo_news(reczoo_archive)
        train_behaviors = load_reczoo_behaviors(
            reczoo_archive, "train", config["train_impressions_limit"]
        )
        dev_behaviors = load_reczoo_behaviors(
            reczoo_archive, "dev", config["evaluation_impressions"]
        )
        dataset_source = "reczoo/MIND_small_x1 Hugging Face mirror"
    else:
        train_news = load_news(args.data_dir / "train" / "news.tsv")
        dev_news = load_news(args.data_dir / "dev" / "news.tsv")
        all_news = {**train_news, **dev_news}
        train_behaviors = load_behaviors(
            args.data_dir / "train" / "behaviors.tsv", config["train_impressions_limit"]
        )
        dev_behaviors = load_behaviors(
            args.data_dir / "dev" / "behaviors.tsv", config["evaluation_impressions"]
        )
        dataset_source = "official MIND-small archives"
    store = FeatureStore(config["max_title_tokens"]).fit(
        all_news, config["min_token_frequency"], config["max_vocab_size"]
    )
    print(f"news={len(store.news_ids)} train_impressions={len(train_behaviors)} dev_impressions={len(dev_behaviors)}", flush=True)

    model, retrieval_losses, pair_count = train_retriever(config, store, train_behaviors, device)
    catalog = encode_catalog(model, store, device)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = args.artifacts_dir / "catalog_embeddings.npy"
    index_path = args.artifacts_dir / "catalog_hnsw.faiss"
    np.save(catalog_path, catalog)
    build_ann(catalog_path, index_path, config)
    popularity = popularity_counts(train_behaviors)
    ranker_train_end = config["ranker_train_impressions"]
    calibration_end = ranker_train_end + config["ranker_calibration_impressions"]
    final_test_behaviors = dev_behaviors[calibration_end:]
    retrieval_metrics = evaluate_retrieval(
        model, store, catalog, final_test_behaviors, popularity, config, device, index_path
    )
    ann_metrics = hnsw_quality(catalog_path, index_path, config["seed"])
    ranker, ranker_losses, ranker_examples = train_ranker(
        config, dev_behaviors[:ranker_train_end], store, model, catalog, popularity, device
    )
    calibration_config = dict(config)
    calibration_config["ranker_train_impressions"] = 0
    selected_weight, calibration_metrics = tune_residual_weight(
        ranker,
        model,
        store,
        catalog,
        dev_behaviors[ranker_train_end:calibration_end],
        popularity,
        calibration_config,
        device,
    )
    ranker.residual_weight = selected_weight
    config["ranker_residual_weight"] = selected_weight
    ranker_metrics = evaluate_ranker(
        ranker, model, store, catalog, final_test_behaviors, popularity, config, device
    )
    ranker_metrics["calibration_ndcg@10_by_weight"] = calibration_metrics

    store.save(args.artifacts_dir)
    torch.save(model.state_dict(), args.artifacts_dir / "two_tower.pt")
    torch.save(ranker.state_dict(), args.artifacts_dir / "ranker.pt")
    np.save(args.artifacts_dir / "popularity.npy", np.asarray([popularity[item] for item in store.news_ids]))
    (args.artifacts_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    report = {
        "data": {
            "dataset": "MIND-small",
            "source": dataset_source,
            "catalog_items": len(store.news_ids),
            "train_impressions": len(train_behaviors),
            "dev_impressions": len(dev_behaviors),
            "retrieval_training_pairs": pair_count,
            "ranker_training_examples": ranker_examples,
            "ranker_refresh_impressions": ranker_train_end,
            "ranker_calibration_impressions": config["ranker_calibration_impressions"],
            "final_test_impressions": len(final_test_behaviors),
        },
        "model": {"embedding_dimension": config["embedding_dim"], "seed": config["seed"]},
        "training": {"retrieval_loss": retrieval_losses, "ranker_loss": ranker_losses},
        "retrieval": retrieval_metrics,
        "ann": ann_metrics,
        "ranking": ranker_metrics,
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
        },
    }
    (args.artifacts_dir / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

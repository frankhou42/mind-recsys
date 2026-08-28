from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class NewsEncoder(nn.Module):
    def __init__(self, vocab_size: int, category_count: int, subcategory_count: int, dimension: int):
        super().__init__()
        self.word_embedding = nn.Embedding(vocab_size, dimension, padding_idx=0)
        self.category_embedding = nn.Embedding(category_count, dimension)
        self.subcategory_embedding = nn.Embedding(subcategory_count, dimension)
        self.projection = nn.Sequential(
            nn.Linear(dimension * 3, dimension),
            nn.ReLU(),
            nn.Linear(dimension, dimension),
        )

    def forward(self, titles: torch.Tensor, categories: torch.Tensor, subcategories: torch.Tensor) -> torch.Tensor:
        mask = (titles != 0).unsqueeze(-1)
        words = self.word_embedding(titles)
        pooled = (words * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        combined = torch.cat(
            [pooled, self.category_embedding(categories), self.subcategory_embedding(subcategories)], dim=-1
        )
        return F.normalize(self.projection(combined), dim=-1)


class TwoTower(nn.Module):
    def __init__(self, news_encoder: NewsEncoder):
        super().__init__()
        self.news_encoder = news_encoder
        self.user_projection = nn.Sequential(
            nn.Linear(news_encoder.projection[-1].out_features, news_encoder.projection[-1].out_features),
            nn.ReLU(),
            nn.Linear(news_encoder.projection[-1].out_features, news_encoder.projection[-1].out_features),
        )

    def encode_users(self, history_embeddings: torch.Tensor, history_mask: torch.Tensor) -> torch.Tensor:
        mask = history_mask.unsqueeze(-1)
        pooled = (history_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return F.normalize(self.user_projection(pooled), dim=-1)

    def contrastive_loss(self, user_embeddings: torch.Tensor, item_embeddings: torch.Tensor) -> torch.Tensor:
        logits = user_embeddings @ item_embeddings.T / 0.07
        labels = torch.arange(logits.shape[0], device=logits.device)
        return F.cross_entropy(logits, labels)


class Ranker(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.residual_weight = 1.0
        input_dim = embedding_dim * 3 + 3
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    @staticmethod
    def features(
        users: torch.Tensor,
        items: torch.Tensor,
        category_match: torch.Tensor,
        log_popularity: torch.Tensor,
    ) -> torch.Tensor:
        dot = (users * items).sum(dim=-1, keepdim=True)
        return torch.cat([users, items, users * items, dot, category_match[:, None], log_popularity[:, None]], dim=-1)

    def forward(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
        category_match: torch.Tensor,
        log_popularity: torch.Tensor,
    ) -> torch.Tensor:
        retrieval_logit = 5.0 * (users * items).sum(dim=-1)
        residual = self.network(self.features(users, items, category_match, log_popularity)).squeeze(-1)
        return retrieval_logit + self.residual_weight * residual

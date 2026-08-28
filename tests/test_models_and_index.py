import torch
from mind_recsys.models import NewsEncoder, Ranker, TwoTower


def test_model_shapes_and_normalization():
    encoder = NewsEncoder(vocab_size=20, category_count=4, subcategory_count=6, dimension=8)
    model = TwoTower(encoder)
    titles = torch.tensor([[1, 2, 0], [3, 4, 5]])
    items = encoder(titles, torch.tensor([1, 2]), torch.tensor([2, 3]))
    users = model.encode_users(items[:, None, :], torch.ones(2, 1))
    ranker = Ranker(8)
    scores = ranker(users, items, torch.ones(2), torch.zeros(2))
    assert items.shape == users.shape == (2, 8)
    assert torch.linalg.vector_norm(items, dim=1).allclose(torch.ones(2), atol=1e-5)
    assert scores.shape == (2,)

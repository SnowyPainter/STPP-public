import torch

from models.psd import implied_count_logits


def test_implied_count_distribution_is_normalized():
    retained = torch.tensor([[0.2, 0.7, 0.0], [0.9, 0.1, 0.4]])
    inserted = torch.tensor([1.5, 3.0])
    probability = implied_count_logits(retained, inserted, maximum=12).exp()
    assert torch.allclose(probability.sum(dim=1), torch.ones(2), atol=2e-6)


def test_implied_count_mean_matches_native_components_without_truncation():
    retained = torch.tensor([[0.2, 0.7], [0.9, 0.1]])
    inserted = torch.tensor([1.5, 3.0])
    probability = implied_count_logits(retained, inserted, maximum=30).exp()
    counts = torch.arange(31, dtype=probability.dtype)
    mean = (probability * counts).sum(dim=1)
    assert torch.allclose(mean, retained.sum(dim=1) + inserted, atol=2e-4)

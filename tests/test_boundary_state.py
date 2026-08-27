import torch

from models.operators.boundary_state import (
    BoundaryStateAggregation,
    BoundaryActivityTilt,
    CenteredBoundaryActivityTilt,
    ResidualBoundaryStateAggregation,
    install_eventflow_residual_boundary_state,
)


def test_recent_event_changes_state_more_than_old_event():
    operator = BoundaryStateAggregation()
    embedding = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    recent = operator(embedding, torch.tensor([[0.9, 0.0]]), mask, torch.tensor([1.0]))
    old = operator(embedding, torch.tensor([[0.0, 0.9]]), mask, torch.tensor([1.0]))
    assert recent[0, 0] > old[0, 0]


def test_padding_does_not_change_state():
    operator = BoundaryStateAggregation().eval()
    one = operator(torch.tensor([[[1.0, 2.0]]]), torch.tensor([[0.5]]),
                   torch.tensor([[True]]), torch.tensor([1.0]))
    padded = operator(torch.tensor([[[1.0, 2.0], [99.0, 99.0]]]),
                      torch.tensor([[0.5, 0.0]]), torch.tensor([[True, False]]),
                      torch.tensor([1.0]))
    torch.testing.assert_close(one, padded)


def test_residual_is_exact_noop_at_initialization():
    operator = ResidualBoundaryStateAggregation()
    global_state = torch.randn(2, 4)
    embedding = torch.randn(2, 3, 4)
    times = torch.tensor([[0.1, 0.3, 0.0], [0.2, 0.4, 0.6]])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    boundary = torch.tensor([0.8, 0.8])
    actual = operator(global_state, embedding, times, mask, boundary)
    assert torch.equal(actual, global_state)


def test_installed_residual_matches_upstream_logits_at_initialization():
    from models.eventflow import build_eventflow_count_model

    torch.manual_seed(3)
    baseline = build_eventflow_count_model(
        layers=2, d_model=16, d_ff=32, heads=4, dropout=0.0, n_max=8
    ).eval()
    modified = build_eventflow_count_model(
        layers=2, d_model=16, d_ff=32, heads=4, dropout=0.0, n_max=8
    ).eval()
    modified.load_state_dict(baseline.state_dict())
    install_eventflow_residual_boundary_state(modified)
    histories = torch.tensor([[0.1, 0.4, 0.0], [0.2, 0.3, 0.6]])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    boundary = torch.tensor([0.8, 0.8])
    assert torch.equal(
        modified.point_logits(histories * mask, mask, boundary),
        baseline.point_logits(histories * mask, mask, boundary),
    )


def test_activity_tilt_is_noop_then_moves_high_counts_monotonically():
    operator = BoundaryActivityTilt(n_max=4)
    logits = torch.zeros(1, 5)
    times = torch.tensor([[0.2, 0.7]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    boundary = torch.tensor([0.8])
    assert torch.equal(operator(logits, times, mask, boundary), logits)
    operator.strength.data.fill_(1.0)
    tilted = operator(logits, times, mask, boundary)
    assert torch.all(torch.diff(tilted, dim=1) > 0)


def test_centered_activity_tilt_leaves_mean_activity_unchanged():
    operator = CenteredBoundaryActivityTilt(n_max=4)
    times = torch.tensor([[0.2, 0.7]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    boundary = torch.tensor([0.8])
    operator.activity_center.copy_(operator.activity(times, mask, boundary)[0])
    operator.strength.data.fill_(2.0)
    logits = torch.randn(1, 5)
    torch.testing.assert_close(operator(logits, times, mask, boundary), logits)

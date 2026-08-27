"""API-compatible CPU fallback for HoTPP's batched Hungarian matching.

The official CUDA extension does not build against every CUDA toolkit.  This
implements the same row-to-column assignment interface with SciPy; assignment
is non-differentiable in both implementations.
"""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def batch_linear_assignment(costs: torch.Tensor) -> torch.Tensor:
    if costs.ndim != 3:
        raise ValueError("expected costs with shape (batch, rows, columns)")
    result = np.full(costs.shape[:2], -1, dtype=np.int64)
    for index, matrix in enumerate(costs.detach().float().cpu().numpy()):
        rows, columns = linear_sum_assignment(matrix)
        result[index, rows] = columns
    return torch.as_tensor(result, device=costs.device)

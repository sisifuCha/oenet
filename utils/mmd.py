import torch


def _rbf_kernel(X: torch.Tensor, Y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    XX = (X ** 2).sum(dim=1, keepdim=True)
    YY = (Y ** 2).sum(dim=1, keepdim=True)
    XY = X @ Y.T
    dist_sq = XX + YY.T - 2 * XY
    return torch.exp(-dist_sq / (2 * sigma ** 2))


def compute_mmd(X: torch.Tensor, Y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Unbiased MMD^2 estimate between two embedding sets."""
    if X.shape[0] == 0 or Y.shape[0] == 0:
        return torch.tensor(0.0, device=X.device)
    Kxx = _rbf_kernel(X, X, sigma)
    Kyy = _rbf_kernel(Y, Y, sigma)
    Kxy = _rbf_kernel(X, Y, sigma)
    nx, ny = X.shape[0], Y.shape[0]
    mmd = Kxx.sum() / (nx * nx) + Kyy.sum() / (ny * ny) - 2 * Kxy.sum() / (nx * ny)
    return mmd.clamp(min=0.0)

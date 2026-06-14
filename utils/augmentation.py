import torch


def weak_augment(x: torch.Tensor, noise_std: float = 0.01) -> torch.Tensor:
    """Small Gaussian jitter + light masking."""
    noise = torch.randn_like(x) * noise_std
    mask = (torch.rand_like(x) > 0.05).float()
    return (x + noise) * mask


def strong_augment(x: torch.Tensor, noise_std: float = 0.05, mask_ratio: float = 0.2) -> torch.Tensor:
    """Stronger jitter + random feature masking."""
    noise = torch.randn_like(x) * noise_std
    mask = (torch.rand_like(x) > mask_ratio).float()
    return (x + noise) * mask

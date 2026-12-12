import torch


def rotary(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    x1, x2 = x.float().chunk(2, dim=-1)
    cos = cos[:, None, :].to(dtype=x1.dtype)
    sin = sin[:, None, :].to(dtype=x1.dtype)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)

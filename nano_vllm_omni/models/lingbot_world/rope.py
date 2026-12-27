"""LingBot-World 的三维旋转位置编码，坐标顺序与 Patch Embedding 一致。"""

import torch


def _rope_axis(
    length: int, dim: int, *, start: int = 0, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """为单个坐标轴的连续绝对位置生成双精度旋转表。"""
    if length <= 0 or start < 0 or dim < 0 or dim % 2:
        raise ValueError("轴长度必须为正，起点必须非负，轴维度必须为非负偶数")
    if dim == 0:
        empty = torch.empty(length, 0, device=device, dtype=torch.float64)
        return empty, empty.clone()
    indices = torch.arange(0, dim, 2, device=device, dtype=torch.float64)
    frequencies = 1.0 / torch.pow(10000, indices / dim)
    positions = torch.arange(start, start + length, device=device, dtype=torch.float64)
    phase = torch.outer(positions, frequencies)
    rotation = torch.polar(torch.ones_like(phase), phase)
    return rotation.real, rotation.imag


def build_3d_rope(
    *, frames: int, height: int, width: int, head_dim: int, start_frame: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """按时间、行、列展平 Patch 网格，返回两张 [Tokens, HeadDim / 2] 表。

    start_frame 为首个 Latent Frame 的绝对位置，height 和 width 为 Patch 网格尺寸。
    """
    if head_dim <= 0 or head_dim % 2:
        raise ValueError("head_dim 必须为正偶数")
    spatial_dim = 2 * (head_dim // 6)
    temporal = _rope_axis(frames, head_dim - 2 * spatial_dim, start=start_frame, device=device)
    rows = _rope_axis(height, spatial_dim, device=device)
    cols = _rope_axis(width, spatial_dim, device=device)

    def combine(t: torch.Tensor, h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        grid = (frames, height, width, -1)
        axes = (
            t[:, None, None, :].expand(grid),
            h[None, :, None, :].expand(grid),
            w[None, None, :, :].expand(grid),
        )
        return torch.cat(axes, dim=-1).flatten(0, 2)

    return combine(temporal[0], rows[0], cols[0]), combine(temporal[1], rows[1], cols[1])


def apply_rotary_embedding(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """对 Q 或 K 的相邻通道成对旋转，所有 Batch 和 Head 共享位置表。"""
    if x.ndim != 4 or not x.is_floating_point() or not x.size(-1) or x.size(-1) % 2:
        raise ValueError("输入应为 [B, Tokens, Heads, HeadDim] 浮点张量，HeadDim 为正偶数")
    if cos.shape != (x.size(1), x.size(-1) // 2) or sin.shape != cos.shape:
        raise ValueError("旋转表形状必须为 [Tokens, HeadDim / 2]")
    with torch.autocast(x.device.type, enabled=False):
        pairs = x.double().unflatten(-1, (-1, 2)).contiguous()
        rotation = torch.complex(cos.double(), sin.double())[None, :, None, :]
        rotated = torch.view_as_complex(pairs) * rotation
        return torch.view_as_real(rotated).flatten(-2).to(x.dtype)

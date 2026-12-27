"""验证三维位置编码的几何、绝对坐标和旋转精度。"""

import pytest
import torch

from nano_vllm_omni.models.lingbot_world.rope import _rope_axis, apply_rotary_embedding, build_3d_rope

CPU = torch.device("cpu")


def tables(start=0, height=4, width=4, dim=32):
    return build_3d_rope(frames=3, height=height, width=width, head_dim=dim, start_frame=start, device=CPU)


def test_rope_axis():
    cos, sin = _rope_axis(3, 8, start=2, device=CPU)
    phase = torch.tensor([[p, p / 10, p / 100, p / 1000] for p in (2, 3, 4)], dtype=torch.float64)
    torch.testing.assert_close(cos, phase.cos())
    torch.testing.assert_close(sin, phase.sin())
    assert _rope_axis(3, 0, device=CPU)[0].shape == (3, 0)


def test_14b_chunk_one():
    cos, sin = tables(3, 30, 52, 128)
    assert cos.shape == sin.shape == (4680, 64)
    # 展平索引 1560 对应绝对位置 (4, 0, 0)。
    for table, axis, origin in zip((cos, sin), _rope_axis(1, 44, start=4, device=CPU), (1, 0)):
        torch.testing.assert_close(table[1560, :22], axis[0])
        assert (table[1560, 22:] == origin).all()


@pytest.mark.parametrize("start", [0, 3, 1026])
def test_token_order_and_absolute_offset(start):
    cos, sin = tables(start, 2, 5)
    # 独立按 Patch 展平索引还原非方形网格的三个坐标。
    i = torch.arange(30)
    positions = (start + i // 10, i // 5 % 2, i % 5)
    phase = torch.cat([
        pos[:, None] * 10000.0 ** (-torch.arange(n, dtype=torch.float64) / n)
        for pos, n in zip(positions, (6, 5, 5))
    ], dim=1)
    torch.testing.assert_close(cos, phase.cos(), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(sin, phase.sin(), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16, torch.float16])
def test_rotation_matches_real_formula(dtype):
    cos, sin = tables()
    assert cos.shape == sin.shape == (48, 16)
    x = torch.randn(2, 4, 48, 32, generator=torch.Generator().manual_seed(42)).transpose(1, 2).to(dtype)
    y = apply_rotary_embedding(x, cos, sin)
    assert y.dtype == x.dtype and y.shape == x.shape
    assert torch.equal(y[:, 0], x[:, 0])
    a, b = x.double()[..., ::2], x.double()[..., 1::2]
    c, s = cos[:, None, :], sin[:, None, :]
    expected = torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)
    torch.testing.assert_close(y, expected.to(dtype))
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))


def test_invalid_geometry():
    with pytest.raises(ValueError):
        tables(dim=31)
    with pytest.raises(ValueError):
        tables(start=-1)
    with pytest.raises(ValueError):
        tables(width=0)
    with pytest.raises(ValueError):
        _rope_axis(3, 5, device=CPU)
    with pytest.raises(ValueError):
        apply_rotary_embedding(torch.zeros(1, 47, 4, 32), *tables())

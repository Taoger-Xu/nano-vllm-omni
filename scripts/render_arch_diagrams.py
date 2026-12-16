#!/usr/bin/env python3
"""生成与 vLLM-Omni 论文/演讲风格一致的双栏架构图（SVG -> 2x PNG）。

每张图采用左/右双栏布局：
- 左栏（Model View）：自底向上的模型计算流（输入模态 -> 编码器 -> Token/Latent 方块 -> 主干层 -> 解码器 -> 输出）
- 右栏（Engine Execution View）：nano-vllm-omni 引擎执行流（Request -> Processor -> 粉色嵌套 Stage + 红色自循环箭头 -> Connector -> OmniOutput）
"""

from __future__ import annotations

import os
from html import escape

import cairosvg

OUT_DIR = "/home/xujintao/intro/nano-vllm-omni/assets/diagrams"

# 调色板（复刻参考演讲稿的清爽柔和配色）
BG = "#FFFFFF"
INK = "#1E242B"
MUTED = "#525C68"
CREAM = "#FFF8CC"
LAVENDER = "#DCE8FF"
SKY = "#5CB8FF"
AMBER = "#FFC83D"
MINT = "#C8F0DF"
PINK_OUTER = "#F7CFD8"
PINK_INNER = "#FBE2E8"
YELLOW_PROC = "#FCEB9A"
RUST_RED = "#B23015"
BORDER_DARK = "#1E242B"
BORDER_MID = "#4A525D"


def svg_header(title: str, subtitle: str, w: int = 1320, h: int = 590) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <defs>
    <style>
      .title {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 26px; font-weight: 700; fill: {INK}; }}
      .subtitle {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 16px; font-weight: 600; fill: {MUTED}; }}
      .panel-label {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 18px; font-weight: 700; fill: {INK}; }}
      .box-title {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 15px; font-weight: 700; fill: {INK}; }}
      .box-sub {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 13px; font-weight: 500; fill: {INK}; }}
      .stage-title {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 14px; font-weight: 700; fill: {INK}; }}
      .stage-sub {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 13px; font-weight: 500; fill: {INK}; }}
      .conn-label {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 12.5px; font-weight: 700; fill: {INK}; }}
      .loop-label {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 11.5px; font-weight: 700; fill: {RUST_RED}; }}
      .tiny {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 11.5px; font-weight: 600; fill: {MUTED}; }}
    </style>
    <marker id="arrow-black" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{INK}"/>
    </marker>
    <marker id="arrow-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="{RUST_RED}"/>
    </marker>
    <filter id="soft-shadow" x="-5%" y="-5%" width="110%" height="115%">
      <feDropShadow dx="0" dy="1.5" stdDeviation="1.5" flood-color="#000000" flood-opacity="0.08"/>
    </filter>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" fill="{BG}"/>
  <text x="{w/2}" y="38" text-anchor="middle" class="title">{escape(title)}</text>
  <text x="{w/2}" y="62" text-anchor="middle" class="subtitle">{escape(subtitle)}</text>
  <line x1="540" y1="82" x2="540" y2="{h-22}" stroke="#E5E9F0" stroke-width="1.5" stroke-dasharray="6,6"/>
"""


def rect_box(
    x: float,
    y: float,
    w: float,
    h: float,
    lines: list[str],
    fill: str = "#FFFFFF",
    stroke: str = BORDER_DARK,
    sw: float = 2.0,
    rx: float = 4,
    cls: str = "box-title",
    sub_cls: str = "box-sub",
    shadow: bool = False,
) -> str:
    flt = ' filter="url(#soft-shadow)"' if shadow else ""
    out = [f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{flt}/>']
    n = len(lines)
    lh = 18
    start_y = y + h / 2 - (n - 1) * lh / 2 + 5
    for idx, line in enumerate(lines):
        c = cls if idx == 0 else sub_cls
        out.append(f'  <text x="{x + w/2}" y="{start_y + idx * lh}" text-anchor="middle" class="{c}">{escape(line)}</text>')
    return "\n".join(out)


def token_squares(x_start: float, y: float, count: int, color: str, size: float = 18, gap: float = 6) -> str:
    parts = []
    for i in range(count):
        parts.append(f'  <rect x="{x_start + i * (size + gap)}" y="{y}" width="{size}" height="{size}" rx="2" fill="{color}"/>')
    return "\n".join(parts)


def up_arrow(x: float, y1: float, y2: float) -> str:
    return f'  <line x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" stroke="{RUST_RED}" stroke-width="3.2" marker-end="url(#arrow-red)"/>'


def ortho_arrow(points: list[tuple[float, float]]) -> str:
    d = "M " + " L ".join(f"{px},{py}" for px, py in points)
    return f'  <path d="{d}" fill="none" stroke="{INK}" stroke-width="2.0" marker-end="url(#arrow-black)"/>'


def curved_loop_right(cx: float, cy: float, r: float = 20, label: str = "", label_below: bool = False) -> str:
    x1, y1 = cx + 8, cy - r
    x2, y2 = cx + 8, cy + r
    d = f"M {x1},{y1} A {r},{r} 0 1,1 {x2},{y2}"
    out = [f'  <path d="{d}" fill="none" stroke="{RUST_RED}" stroke-width="3.4" marker-end="url(#arrow-red)"/>']
    if label:
        if label_below:
            out.append(f'  <text x="{cx + r + 2}" y="{cy + r + 30}" text-anchor="middle" class="loop-label">{escape(label)}</text>')
        else:
            out.append(f'  <text x="{cx + r + 14}" y="{cy + 4}" text-anchor="start" class="loop-label">{escape(label)}</text>')
    return "\n".join(out)


def curved_loop_left(cx: float, cy: float, r: float = 20, label: str = "", label_below: bool = False) -> str:
    x1, y1 = cx - 8, cy + r
    x2, y2 = cx - 8, cy - r
    d = f"M {x1},{y1} A {r},{r} 0 1,1 {x2},{y2}"
    out = [f'  <path d="{d}" fill="none" stroke="{RUST_RED}" stroke-width="3.4" marker-end="url(#arrow-red)"/>']
    if label:
        if label_below:
            out.append(f'  <text x="{cx - r - 6}" y="{cy + r + 24}" text-anchor="middle" class="loop-label">{escape(label)}</text>')
        else:
            out.append(f'  <text x="{cx - r - 12}" y="{cy + 4}" text-anchor="end" class="loop-label">{escape(label)}</text>')
    return "\n".join(out)


def connector_label(x: float, y: float, line1: str, line2: str = "") -> str:
    parts = [f'  <text x="{x}" y="{y}" text-anchor="middle" class="conn-label">{escape(line1)}</text>']
    if line2:
        parts.append(f'  <text x="{x}" y="{y + 15}" text-anchor="middle" class="tiny">{escape(line2)}</text>')
    return "\n".join(parts)


def omni_stage_box(
    x: float,
    y: float,
    w: float,
    h: float,
    stage_title: str,
    worker_title: str,
    engine_lines: list[str],
) -> str:
    out = [
        f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{PINK_OUTER}" stroke="{BORDER_MID}" stroke-width="1.6" filter="url(#soft-shadow)"/>',
        f'  <text x="{x + w/2}" y="{y + 22}" text-anchor="middle" class="stage-title">{escape(stage_title)}</text>',
        f'  <rect x="{x + 14}" y="{y + 32}" width="{w - 28}" height="{h - 44}" rx="3" fill="{PINK_INNER}" stroke="{BORDER_MID}" stroke-width="1.3"/>',
        f'  <text x="{x + w/2}" y="{y + 52}" text-anchor="middle" class="stage-sub">{escape(worker_title)}</text>',
    ]
    ey = y + 60
    eh = h - 80
    out.append(rect_box(x + 26, ey, w - 52, eh, engine_lines, fill="#FFFFFF", stroke=BORDER_MID, sw=1.3, rx=2, cls="stage-sub", sub_cls="tiny"))
    return "\n".join(out)


def icon_waveform(cx: float, cy: float, w: float = 76) -> str:
    heights = [6, 14, 24, 10, 28, 18, 8, 22, 14, 26, 12, 16, 6]
    step = w / len(heights)
    x0 = cx - w / 2
    parts = []
    for i, bh in enumerate(heights):
        parts.append(f'  <rect x="{x0 + i*step:.1f}" y="{cy - bh/2:.1f}" width="3.2" height="{bh}" rx="1.5" fill="{INK}"/>')
    return "\n".join(parts)


def icon_image_frame(cx: float, cy: float) -> str:
    x, y = cx - 22, cy - 16
    return f"""  <rect x="{x}" y="{y}" width="44" height="32" rx="4" fill="#EAF3FF" stroke="{INK}" stroke-width="1.8"/>
  <circle cx="{x+13}" cy="{y+11}" r="4" fill="#FF9F43"/>
  <path d="M {x+4},{y+28} L {x+16},{y+16} L {x+25},{y+24} L {x+33},{y+14} L {x+40},{y+28} Z" fill="#4A90E2"/>"""


def icon_video_strip(cx: float, cy: float) -> str:
    x, y = cx - 32, cy - 16
    parts = [f'  <rect x="{x}" y="{y}" width="64" height="32" rx="4" fill="#2B333E" stroke="{INK}" stroke-width="1.6"/>']
    for i in range(3):
        fx = x + 6 + i * 19
        parts.append(f'  <rect x="{fx}" y="{y+6}" width="14" height="20" rx="1.5" fill="#74B9FF"/>')
    return "\n".join(parts)


def icon_doc(cx: float, cy: float) -> str:
    x, y = cx - 15, cy - 17
    return f"""  <rect x="{x}" y="{y}" width="30" height="34" rx="3" fill="#F4F6F9" stroke="{INK}" stroke-width="1.8"/>
  <line x1="{x+6}" y1="{y+10}" x2="{x+24}" y2="{y+10}" stroke="{MUTED}" stroke-width="2"/>
  <line x1="{x+6}" y1="{y+17}" x2="{x+24}" y2="{y+17}" stroke="{MUTED}" stroke-width="2"/>
  <line x1="{x+6}" y1="{y+24}" x2="{x+18}" y2="{y+24}" stroke="{MUTED}" stroke-width="2"/>"""


def icon_noise(cx: float, cy: float) -> str:
    x, y = cx - 20, cy - 15
    colors = ["#CBD5E1", "#64748B", "#94A3B8", "#334155", "#E2E8F0", "#475569"]
    parts = [f'  <rect x="{x}" y="{y}" width="40" height="30" rx="3" fill="#FFFFFF" stroke="{INK}" stroke-width="1.6"/>']
    for r in range(3):
        for c in range(4):
            col = colors[(r * 5 + c * 3) % len(colors)]
            parts.append(f'  <rect x="{x+4+c*8}" y="{y+3+r*8}" width="7" height="7" fill="{col}"/>')
    return "\n".join(parts)


def icon_camera_action(cx: float, cy: float) -> str:
    x, y = cx - 24, cy - 14
    return f"""  <rect x="{x}" y="{y}" width="32" height="24" rx="4" fill="#DFF2FF" stroke="{INK}" stroke-width="1.8"/>
  <polygon points="{x+32},{y+7} {x+44},{y+2} {x+44},{y+22} {x+32},{y+17}" fill="#5CB8FF" stroke="{INK}" stroke-width="1.6"/>
  <circle cx="{x+16}" cy="{y+12}" r="5" fill="#FFFFFF" stroke="{INK}" stroke-width="1.5"/>"""


def save_svg_and_png(name: str, svg_text: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    svg_path = os.path.join(OUT_DIR, f"{name}.svg")
    png_path = os.path.join(OUT_DIR, f"{name}.png")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg_text)
    cairosvg.svg2png(bytestring=svg_text.encode("utf-8"), write_to=png_path, scale=2.0)
    print(f"Generated {png_path}")


# =====================================================================
# 1. Category 1: Omni Audio / Interactive (Qwen2.5-Omni-3B)
# =====================================================================
def build_arch_1() -> str:
    p = [svg_header("Category 1: Multi-Stage Omni Audio Model", "Example: Qwen2.5-Omni-3B  |  Topology: ARStage -> ARStage -> GenerationStage")]
    p.append('  <text x="260" y="102" text-anchor="middle" class="panel-label">Model View: Qwen2.5-Omni-3B</text>')
    p.append(icon_waveform(260, 134, 86))
    p.append(up_arrow(260, 184, 154))
    p.append(rect_box(135, 186, 250, 44, ["Token2Wav (Flow + BigVGAN)"], fill=AMBER, sw=2.2, rx=4))
    p.append(token_squares(150, 240, 4, AMBER, 20, 6))
    p.append(token_squares(275, 240, 4, AMBER, 20, 6))
    p.append(rect_box(60, 270, 400, 36, ["AR-decoder (Talker, 896d)"], fill="#FFFFFF", sw=2.4, rx=3))
    p.append(token_squares(87, 316, 3, CREAM, 20, 6))
    p.append(token_squares(210, 316, 3, LAVENDER, 20, 6))
    p.append(token_squares(333, 316, 3, SKY, 20, 6))
    p.append(rect_box(60, 346, 400, 36, ["AR-decoder (Thinker, 2048d)"], fill="#FFFFFF", sw=2.4, rx=3))
    p.append(token_squares(87, 392, 3, CREAM, 20, 6))
    p.append(token_squares(210, 392, 3, LAVENDER, 20, 6))
    p.append(token_squares(333, 392, 3, SKY, 20, 6))
    p.append(rect_box(65, 422, 118, 52, ["Text", "Tokenizer"], fill=CREAM, sw=2.2, rx=10))
    p.append(rect_box(201, 422, 118, 52, ["Visual", "Encoder"], fill=LAVENDER, sw=2.2, rx=10))
    p.append(rect_box(337, 422, 118, 52, ["Audio", "Encoder"], fill=SKY, sw=2.2, rx=10))
    p.append(up_arrow(124, 510, 480))
    p.append(up_arrow(260, 510, 480))
    p.append(up_arrow(396, 510, 480))
    p.append(icon_doc(124, 538))
    p.append(icon_image_frame(260, 538))
    p.append(icon_waveform(396, 538, 70))

    # Right panel (x in [560..1300])
    p.append('  <text x="930" y="102" text-anchor="middle" class="panel-label">nano-vllm-omni Execution View</text>')
    p.append(rect_box(1035, 116, 140, 32, ["OmniRequest"], fill="#FFFFFF", stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub"))
    p.append(rect_box(675, 116, 140, 32, ["Input Processor"], fill=YELLOW_PROC, stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub"))
    p.append(ortho_arrow([(1035, 132), (817, 132)]))
    p.append(ortho_arrow([(745, 148), (745, 174)]))

    p.append(omni_stage_box(640, 176, 210, 130, "Stage 0: ARStage (Thinker)", "ARModelRunner", ["PagedKVCache", "3D MRoPE"]))
    p.append(curved_loop_left(630, 241, 20, "AR Decode", label_below=True))

    p.append(rect_box(652, 338, 186, 42, ["Processor 0->1", "2048->896 Dual-Track"], fill=YELLOW_PROC, stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub", sub_cls="tiny"))
    p.append(ortho_arrow([(745, 306), (745, 336)]))

    p.append(omni_stage_box(995, 176, 210, 130, "Stage 1: ARStage (Talker)", "ARModelRunner", ["PagedKVCache", "Codec Head"]))
    p.append(curved_loop_right(1215, 241, 20, "AR Decode", label_below=True))

    p.append(ortho_arrow([(838, 359), (922, 359), (922, 241), (993, 241)]))
    p.append(connector_label(922, 388, "Connector", "(Async Chunk)"))

    p.append(rect_box(1007, 338, 186, 42, ["Processor 1->2", "Chunk Ramp 4->8->16"], fill=YELLOW_PROC, stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub", sub_cls="tiny"))
    p.append(ortho_arrow([(1100, 306), (1100, 336)]))

    p.append(omni_stage_box(995, 420, 210, 130, "Stage 2: GenerationStage", "Token2Wav Worker", ["DiT Flow + BigVGAN"]))
    p.append(ortho_arrow([(1100, 380), (1100, 418)]))

    p.append(rect_box(652, 420, 186, 42, ["Multimodal", "OutputProcessor"], fill=YELLOW_PROC, stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub", sub_cls="tiny"))
    p.append(ortho_arrow([(995, 485), (922, 485), (922, 441), (840, 441)]))

    p.append(rect_box(652, 492, 186, 58, ["OmniOutput", "Text + 24kHz WAV"], fill="#FFFFFF", stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-title", sub_cls="tiny"))
    p.append(ortho_arrow([(745, 462), (745, 490)]))

    p.append("</svg>")
    return "\n".join(p)


# =====================================================================
# 2. Category 2: 2D Image Diffusion (FLUX / SD3.5 / Qwen-Image)
# =====================================================================
def build_arch_2() -> str:
    p = [svg_header("Category 2: 2D Image Diffusion Model", "Example: FLUX / SD3.5 / Qwen-Image  |  Topology: Single DiffusionStage (4D Latents)")]
    p.append('  <text x="260" y="102" text-anchor="middle" class="panel-label">Model View: 2D MMDiT Pipeline</text>')
    p.append(icon_image_frame(260, 134))
    p.append(up_arrow(260, 184, 156))
    p.append(rect_box(135, 186, 250, 44, ["2D VAE Decoder"], fill=AMBER, sw=2.2, rx=4))
    p.append(token_squares(155, 240, 8, AMBER, 20, 6))
    p.append(rect_box(60, 272, 376, 48, ["2D MMDiT / DiT Backbone", "2D RoPE + AdaLN-Zero + CFG"], fill="#FFFFFF", sw=2.4, rx=3, cls="box-title", sub_cls="tiny"))
    p.append(curved_loop_right(446, 296, 18, "N Steps", label_below=True))
    p.append(token_squares(95, 336, 4, CREAM, 20, 6))
    p.append(token_squares(275, 336, 5, LAVENDER, 20, 6))
    p.append(rect_box(70, 374, 165, 60, ["Text Encoder", "(T5 / CLIP / VLM)"], fill=CREAM, sw=2.2, rx=10, cls="box-title", sub_cls="tiny"))
    p.append(rect_box(270, 374, 175, 60, ["2D Patchify", "4D Noise [B,C,H',W']"], fill=LAVENDER, sw=2.2, rx=10, cls="box-title", sub_cls="tiny"))
    p.append(up_arrow(152, 476, 440))
    p.append(up_arrow(357, 476, 440))
    p.append(icon_doc(152, 505))
    p.append('  <text x="152" y="540" text-anchor="middle" class="tiny">Prompt + Neg</text>')
    p.append(icon_noise(357, 505))
    p.append('  <text x="357" y="540" text-anchor="middle" class="tiny">Gaussian Noise</text>')

    # Right panel
    p.append('  <text x="930" y="102" text-anchor="middle" class="panel-label">nano-vllm-omni Execution View</text>')
    p.append(rect_box(1045, 118, 195, 36, ["ImageDiffRequest"], fill="#FFFFFF", stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub"))
    p.append(rect_box(625, 116, 260, 46, ["prepare_fn(state)", "Text Encode + Init 4D Latents"], fill=YELLOW_PROC, stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub", sub_cls="tiny"))
    p.append(ortho_arrow([(1045, 136), (887, 136)]))
    p.append(ortho_arrow([(755, 162), (755, 204)]))

    p.append(omni_stage_box(615, 206, 280, 154, "Stage 0: DiffusionStage", "denoise_step_fn(active_batch)", ["2D MMDiT + CFG Guidance", "FlowMatch / Euler Scheduler"]))
    p.append(curved_loop_right(910, 283, 24, "step() x N", label_below=True))

    p.append(rect_box(625, 404, 260, 46, ["decode_fn(state)", "2D VAE Decode -> [H, W, 3]"], fill=YELLOW_PROC, stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub", sub_cls="tiny"))
    p.append(ortho_arrow([(755, 360), (755, 402)]))

    p.append(rect_box(1035, 398, 215, 58, ["OmniOutput", "image: [H, W, 3]"], fill="#FFFFFF", stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-title", sub_cls="tiny"))
    p.append(ortho_arrow([(885, 427), (1033, 427)]))
    p.append('  <text x="960" y="416" text-anchor="middle" class="tiny">StageOutput</text>')

    p.append(rect_box(1035, 224, 215, 120, ["Single-GPU Opts", "- Model CPU Offload", "- TeaCache / Cache-DiT", "- Optional CFG-P (2 GPU)"], fill="#F8FAFC", stroke="#CBD5E1", sw=1.4, rx=6, cls="stage-title", sub_cls="tiny"))

    p.append("</svg>")
    return "\n".join(p)


# =====================================================================
# 3. Category 3: 3D Video / AV Diffusion (LingBot-Video-1.3B)
# =====================================================================
def build_arch_3() -> str:
    p = [svg_header("Category 3: 3D Video & Audio-Video Diffusion", "Example: LingBot-Video-1.3B / Wan / MiniMax-H3  |  Topology: DiffusionStage (5D Latents)")]
    p.append('  <text x="260" y="102" text-anchor="middle" class="panel-label">Model View: LingBot-Video-1.3B</text>')
    p.append(icon_video_strip(260, 134))
    p.append(up_arrow(260, 184, 156))
    p.append(rect_box(120, 186, 280, 44, ["3D Video VAE (AutoencoderKLWan)"], fill=AMBER, sw=2.2, rx=4))
    p.append(token_squares(145, 240, 9, AMBER, 19, 6))
    p.append(rect_box(55, 270, 385, 52, ["3D Single-Stream MMDiT (24L, 2048d)", "3D Complex RoPE + FP32 AdaLN-Zero + CFG"], fill="#FFFFFF", sw=2.4, rx=3, cls="box-title", sub_cls="tiny"))
    p.append(curved_loop_right(450, 296, 18, "N Steps", label_below=True))
    p.append(token_squares(86, 336, 4, CREAM, 20, 6))
    p.append(token_squares(266, 336, 6, SKY, 20, 6))
    p.append(rect_box(60, 374, 175, 60, ["Qwen3-VL Encoder", "Prompt Template + Crop"], fill=CREAM, sw=2.2, rx=10, cls="box-title", sub_cls="tiny"))
    p.append(rect_box(255, 374, 195, 60, ["3D Patchify (1x2x2)", "5D [B, 16, F', H', W']"], fill=SKY, sw=2.2, rx=10, cls="box-title", sub_cls="tiny"))
    p.append(up_arrow(147, 476, 440))
    p.append(up_arrow(352, 476, 440))
    p.append(icon_doc(147, 505))
    p.append('  <text x="147" y="540" text-anchor="middle" class="tiny">Prompt (+ Ref)</text>')
    p.append(icon_noise(352, 505))
    p.append('  <text x="352" y="540" text-anchor="middle" class="tiny">5D Spatiotemporal Noise</text>')

    # Right panel
    p.append('  <text x="930" y="102" text-anchor="middle" class="panel-label">nano-vllm-omni Execution View</text>')
    p.append(rect_box(1045, 118, 205, 36, ["LingBotVideoRequest"], fill="#FFFFFF", stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub"))
    p.append(rect_box(610, 116, 285, 48, ["prepare_fn(state)", "Qwen3-VL -> Offload + Init 5D Latents"], fill=YELLOW_PROC, stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub", sub_cls="tiny"))
    p.append(ortho_arrow([(1045, 136), (897, 136)]))
    p.append(ortho_arrow([(752, 164), (752, 202)]))

    p.append(omni_stage_box(605, 204, 295, 156, "Stage 0: DiffusionStage", "denoise_step_fn(active_batch)", ["LingBotVideoTransformer3D (BF16)", "FP32 Guard + CFG + Flow Scheduler"]))
    p.append(curved_loop_right(916, 282, 24, "step() x N", label_below=True))

    p.append(rect_box(610, 404, 285, 48, ["decode_fn(state)", "Offload DiT -> Wan 3D VAE -> [F,H,W,3]"], fill=YELLOW_PROC, stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub", sub_cls="tiny"))
    p.append(ortho_arrow([(752, 360), (752, 402)]))

    p.append(rect_box(1035, 398, 215, 60, ["OmniOutput", "video: [F, H, W, 3] + fps"], fill="#FFFFFF", stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-title", sub_cls="tiny"))
    p.append(ortho_arrow([(895, 428), (1033, 428)]))
    p.append('  <text x="965" y="417" text-anchor="middle" class="tiny">StageOutput</text>')

    p.append(rect_box(1035, 216, 215, 132, ["Key Optimizations", "- FP32 AdaLN/Norm Guard", "- Sequential CPU Offload", "- Tiled 3D VAE Decode", "- Multi-GPU: Ulysses SP"], fill="#F8FAFC", stroke="#CBD5E1", sw=1.4, rx=6, cls="stage-title", sub_cls="tiny"))

    p.append("</svg>")
    return "\n".join(p)


# =====================================================================
# 4. Category 4: Unified AR + Diffusion (BAGEL / Hunyuan Image 3)
# =====================================================================
def build_arch_4() -> str:
    p = [svg_header("Category 4: Unified Understanding + Generation (AR + Diffusion)", "Example: BAGEL / Hunyuan Image 3 / GLM-Image  |  Topology: ARStage -> DiffusionStage")]
    p.append('  <text x="260" y="102" text-anchor="middle" class="panel-label">Model View: Unified MoT / AR+DiT</text>')
    p.append(icon_doc(185, 134))
    p.append(icon_image_frame(325, 134))
    p.append(up_arrow(185, 184, 158))
    p.append(up_arrow(325, 184, 158))
    p.append(rect_box(115, 186, 130, 42, ["CoT Text Head"], fill=CREAM, sw=2.2, rx=4, cls="stage-title"))
    p.append(rect_box(265, 186, 145, 42, ["2D / 3D VAE"], fill=AMBER, sw=2.2, rx=4, cls="stage-title"))
    p.append(token_squares(278, 236, 5, AMBER, 19, 6))
    p.append(rect_box(55, 264, 385, 42, ["Diffusion Expert (Bidirectional DiT)"], fill="#FFFFFF", sw=2.4, rx=3))
    p.append(curved_loop_right(450, 285, 16, "N Steps", label_below=True))
    p.append(token_squares(88, 314, 4, YELLOW_PROC, 18, 6))
    p.append(token_squares(240, 314, 4, YELLOW_PROC, 18, 6))
    p.append('  <text x="255" y="349" text-anchor="middle" class="tiny">Shared KV Cache / Semantic Hidden States</text>')
    p.append(rect_box(55, 360, 385, 40, ["AR Expert (Understanding LLM, Causal)"], fill="#FFFFFF", sw=2.4, rx=3))
    p.append(token_squares(86, 410, 3, CREAM, 19, 6))
    p.append(token_squares(208, 410, 3, LAVENDER, 19, 6))
    p.append(token_squares(330, 410, 3, SKY, 19, 6))
    p.append(rect_box(60, 438, 118, 48, ["Text", "Tokenizer"], fill=CREAM, sw=2.2, rx=10))
    p.append(rect_box(196, 438, 118, 48, ["ViT", "Encoder"], fill=LAVENDER, sw=2.2, rx=10))
    p.append(rect_box(332, 438, 118, 48, ["Noise", "Patchify"], fill=SKY, sw=2.2, rx=10))
    p.append(up_arrow(119, 518, 492))
    p.append(up_arrow(255, 518, 492))
    p.append(up_arrow(391, 518, 492))
    p.append(icon_doc(119, 544))
    p.append(icon_image_frame(255, 544))
    p.append(icon_noise(391, 544))

    # Right panel
    p.append('  <text x="930" y="102" text-anchor="middle" class="panel-label">nano-vllm-omni Execution View</text>')
    p.append(rect_box(1035, 116, 155, 32, ["UnifiedRequest"], fill="#FFFFFF", stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub"))
    p.append(rect_box(670, 116, 150, 32, ["Input Processor"], fill=YELLOW_PROC, stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub"))
    p.append(ortho_arrow([(1035, 132), (822, 132)]))
    p.append(ortho_arrow([(745, 148), (745, 176)]))

    p.append(omni_stage_box(630, 178, 230, 136, "Stage 0: ARStage (Understand)", "ARModelRunner (MoT)", ["PagedKVCache (Causal)", "Hybrid Attention Mask"]))
    p.append(curved_loop_left(618, 246, 20, "AR Decode", label_below=True))

    p.append(rect_box(643, 348, 204, 44, ["KV / Hidden Bridge", "Export Context to DiT"], fill=YELLOW_PROC, stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub", sub_cls="tiny"))
    p.append(ortho_arrow([(745, 314), (745, 346)]))

    p.append(omni_stage_box(990, 178, 230, 136, "Stage 1: DiffusionStage (Gen)", "denoise_step_fn", ["DiT Expert + Shared KV", "CFG + Flow Scheduler"]))
    p.append(curved_loop_right(1232, 246, 20, "N Steps", label_below=True))

    p.append(ortho_arrow([(847, 370), (924, 370), (924, 246), (988, 246)]))
    p.append(connector_label(924, 398, "Connector", "(KV / Hidden)"))

    p.append(rect_box(1002, 348, 206, 44, ["decode_fn (2D / 3D VAE)", "Render Image / 3D Asset"], fill=YELLOW_PROC, stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub", sub_cls="tiny"))
    p.append(ortho_arrow([(1105, 314), (1105, 346)]))

    p.append(rect_box(805, 476, 240, 62, ["OmniOutput", "CoT Text + Image / 3D"], fill="#FFFFFF", stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-title", sub_cls="tiny"))
    p.append(ortho_arrow([(1105, 392), (1105, 507), (1047, 507)]))
    p.append(ortho_arrow([(745, 392), (745, 507), (803, 507)]))

    p.append("</svg>")
    return "\n".join(p)


# =====================================================================
# 5. Category 5: World Models & VLA (LingBot-World 2.0 / DreamZero / Cosmos 3)
# =====================================================================
def build_arch_5() -> str:
    p = [svg_header("Category 5: World Models & Embodied VLA", "Example: LingBot-World 2.0 / DreamZero / Cosmos 3  |  Topology: Causal Diffusion <-> Streaming VAE")]
    p.append('  <text x="260" y="102" text-anchor="middle" class="panel-label">Model View: Causal World Model</text>')
    p.append(icon_video_strip(180, 134))
    p.append('  <text x="348" y="138" text-anchor="middle" class="stage-title">Robot Action Chunk</text>')
    p.append(up_arrow(180, 184, 156))
    p.append(up_arrow(348, 184, 156))
    p.append(rect_box(90, 186, 180, 44, ["Streaming 3D", "Causal VAE"], fill=AMBER, sw=2.2, rx=4, cls="stage-title", sub_cls="tiny"))
    p.append(rect_box(282, 186, 140, 44, ["Action Policy", "Head (VLA)"], fill=MINT, sw=2.2, rx=4, cls="stage-title", sub_cls="tiny"))
    p.append(token_squares(110, 240, 6, AMBER, 19, 6))
    p.append(token_squares(298, 240, 4, MINT, 19, 6))
    p.append(rect_box(55, 270, 385, 52, ["Causal 3D DiT (Chunk KV Cache)", "2-4 Steps/Chunk + Camera/Action Cond"], fill="#FFFFFF", sw=2.4, rx=3, cls="box-title", sub_cls="tiny"))
    p.append(curved_loop_right(450, 296, 18, "Chunk t+1", label_below=True))
    p.append(token_squares(82, 338, 3, CREAM, 20, 6))
    p.append(token_squares(204, 338, 3, LAVENDER, 20, 6))
    p.append(token_squares(328, 338, 3, SKY, 20, 6))
    p.append(rect_box(60, 376, 118, 56, ["Text / Goal", "Encoder"], fill=CREAM, sw=2.2, rx=10, cls="stage-title", sub_cls="tiny"))
    p.append(rect_box(196, 376, 118, 56, ["History Obs", "VAE Enc"], fill=LAVENDER, sw=2.2, rx=10, cls="stage-title", sub_cls="tiny"))
    p.append(rect_box(332, 376, 118, 56, ["Pose / Action", "Plucker Ray"], fill=SKY, sw=2.2, rx=10, cls="stage-title", sub_cls="tiny"))
    p.append(up_arrow(119, 476, 438))
    p.append(up_arrow(255, 476, 438))
    p.append(up_arrow(391, 476, 438))
    p.append(icon_doc(119, 507))
    p.append(icon_image_frame(255, 507))
    p.append(icon_camera_action(391, 507))
    p.append('  <text x="391" y="542" text-anchor="middle" class="tiny">Camera / Control</text>')

    # Right panel
    p.append('  <text x="930" y="102" text-anchor="middle" class="panel-label">nano-vllm-omni Execution View</text>')
    p.append(rect_box(1025, 116, 175, 32, ["WorldModelRequest"], fill="#FFFFFF", stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub"))
    p.append(rect_box(650, 116, 190, 32, ["Obs + Pose Processor"], fill=YELLOW_PROC, stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub"))
    p.append(ortho_arrow([(1025, 132), (842, 132)]))
    p.append(ortho_arrow([(745, 148), (745, 178)]))

    p.append(omni_stage_box(625, 180, 240, 144, "Stage 0: CausalDiffusionStage", "Chunk Rollout Runner", ["Causal 3D DiT + Chunk KV", "Optional Action Head"]))
    p.append(curved_loop_left(612, 252, 20, "Rollout t", label_below=True))

    p.append(rect_box(643, 356, 204, 42, ["Chunk Bridge Processor", "Emit Latent Chunk + Action"], fill=YELLOW_PROC, stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub", sub_cls="tiny"))
    p.append(ortho_arrow([(745, 324), (745, 354)]))

    p.append(omni_stage_box(990, 180, 235, 144, "Stage 1: GenerationStage", "Streaming Causal VAE", ["3D Causal Conv Cache", "Chunk-by-Chunk Decode"]))
    p.append(curved_loop_right(1236, 252, 20, "Stream", label_below=True))

    p.append(ortho_arrow([(847, 377), (924, 377), (924, 252), (988, 252)]))
    p.append(connector_label(924, 405, "Connector", "(Video Chunk)"))

    p.append(rect_box(1002, 356, 210, 42, ["Stream OutputProcessor", "Pack Live Frames + Action"], fill=YELLOW_PROC, stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-sub", sub_cls="tiny"))
    p.append(ortho_arrow([(1107, 324), (1107, 354)]))

    p.append(rect_box(800, 476, 260, 62, ["OmniOutput (Streaming)", "Live Video Frames + Robot Action"], fill="#FFFFFF", stroke=BORDER_MID, sw=1.5, rx=2, cls="stage-title", sub_cls="tiny"))
    p.append(ortho_arrow([(1107, 398), (1107, 507), (1062, 507)]))

    p.append("</svg>")
    return "\n".join(p)


def main() -> None:
    save_svg_and_png("arch_1_omni_audio", build_arch_1())
    save_svg_and_png("arch_2_image_diffusion", build_arch_2())
    save_svg_and_png("arch_3_video_diffusion", build_arch_3())
    save_svg_and_png("arch_4_unified_ar_diff", build_arch_4())
    save_svg_and_png("arch_5_world_model", build_arch_5())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""仿照 PithTrain 论文 Figure 1 风格，绘制 nano-vllm-omni Agent-Native 总览图。"""

from __future__ import annotations

import os
from html import escape

import cairosvg

OUT_DIR = "/home/xujintao/intro/nano-vllm-omni/assets/diagrams"

BG = "#FFFFFF"
INK = "#1E293B"
MUTED = "#475569"
SLATE_LINE = "#475569"
SLATE_FILL = "#F1F5F9"
SLATE_STROKE = "#64748B"

AMBER_BG = "#FFFBEB"
AMBER_BORDER = "#D99B26"
AMBER_BOX = "#FEF3C7"

BLUE_BG = "#EFF6FF"
BLUE_BOX = "#DBEAFE"
BLUE_BORDER = "#64748B"

GREEN_BG = "#ECFDF5"
GREEN_BORDER = "#86EFAC"

PEACH_BG = "#FFF1EB"
PEACH_BORDER = "#9A5B47"

MINT_BG = "#ECFDF5"
MINT_BORDER = "#4B7F6E"

LAV_BG = "#F3F0FF"
LAV_BORDER = "#6D5A9E"


def build_agent_native_svg() -> str:
    w, h = 1380, 430
    p = [f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <defs>
    <style>
      .h1 {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 21px; font-weight: 700; fill: {INK}; }}
      .h2 {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 17px; font-weight: 700; fill: {INK}; }}
      .h3 {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 15.5px; font-weight: 700; fill: {INK}; }}
      .body {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 14px; font-weight: 500; fill: {INK}; }}
      .body-b {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 14px; font-weight: 700; fill: {INK}; }}
      .small {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 12.5px; font-weight: 500; fill: {MUTED}; }}
      .tiny {{ font-family: "Liberation Sans", "DejaVu Sans", sans-serif; font-size: 11.5px; font-weight: 600; fill: {MUTED}; }}
    </style>
    <marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{SLATE_LINE}"/>
    </marker>
    <marker id="arr-small" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{SLATE_STROKE}"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="{w}" height="{h}" fill="{BG}"/>
"""]

    # =========================================================================
    # Zoom-out subtle wedge from nano-vllm-omni box to Middle Panel
    # =========================================================================
    p.append(f'  <polygon points="482,175 516,24 516,406 482,250" fill="#F8FAFC" opacity="0.85"/>')
    p.append(f'  <line x1="482" y1="175" x2="516" y2="24" stroke="#CBD5E1" stroke-width="1.2" stroke-dasharray="4,4"/>')
    p.append(f'  <line x1="482" y1="250" x2="516" y2="406" stroke="#CBD5E1" stroke-width="1.2" stroke-dasharray="4,4"/>')

    # =========================================================================
    # LEFT PANEL: Agent Loop (x: 20 .. 490)
    # =========================================================================
    # Top loop arrow: Agent -> nano-vllm-omni
    p.append(f'  <path d="M 105,180 L 105,94 Q 105,74 125,74 L 352,74 Q 372,74 372,94 L 372,170" fill="none" stroke="{SLATE_LINE}" stroke-width="2.6" marker-end="url(#arr-slate)"/>')
    p.append('  <text x="238" y="60" text-anchor="middle" class="h2" font-weight="500">actions</text>')
    p.append('  <text x="238" y="120" text-anchor="middle" class="h2">Agent Loop</text>')

    # Bottom loop arrow: nano-vllm-omni -> Agent
    p.append(f'  <path d="M 372,250 L 372,336 Q 372,356 352,356 L 125,356 Q 105,356 105,336 L 105,256" fill="none" stroke="{SLATE_LINE}" stroke-width="2.6" marker-end="url(#arr-slate)"/>')
    p.append('  <text x="238" y="382" text-anchor="middle" class="h2" font-weight="500">feedback</text>')

    # Agent box + crisp robot icon
    p.append(f'  <rect x="30" y="182" width="154" height="68" rx="10" fill="{BLUE_BG}" stroke="{SLATE_LINE}" stroke-width="2.2"/>')
    p.append('  <text x="86" y="224" text-anchor="middle" class="h1">Agent</text>')
    # Robot icon at (146, 216)
    rx, ry = 132, 198
    p.append(f"""  <line x1="{rx+17}" y1="{ry-6}" x2="{rx+17}" y2="{ry+2}" stroke="{INK}" stroke-width="2.2"/>
  <circle cx="{rx+17}" cy="{ry-8}" r="3" fill="{INK}"/>
  <rect x="{rx+2}" y="{ry+2}" width="30" height="24" rx="5" fill="{INK}"/>
  <rect x="{rx-3}" y="{ry+9}" width="4" height="10" rx="1.5" fill="{INK}"/>
  <rect x="{rx+33}" y="{ry+9}" width="4" height="10" rx="1.5" fill="{INK}"/>
  <circle cx="{rx+11}" cy="{ry+12}" r="2.8" fill="#FFFFFF"/>
  <circle cx="{rx+23}" cy="{ry+12}" r="2.8" fill="#FFFFFF"/>
  <rect x="{rx+10}" y="{ry+19}" width="14" height="3" rx="1.5" fill="#FFFFFF"/>""")

    # nano-vllm-omni box
    p.append(f'  <rect x="218" y="175" width="264" height="75" rx="10" fill="{BLUE_BG}" stroke="{SLATE_LINE}" stroke-width="2.2"/>')
    p.append('  <text x="350" y="208" text-anchor="middle" class="h1">nano-vllm-omni</text>')
    p.append('  <text x="350" y="233" text-anchor="middle" class="small">Agent-native omni inference</text>')

    # Agent Skills pill
    p.append(f'  <rect x="128" y="276" width="194" height="54" rx="10" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.6"/>')
    p.append('  <text x="225" y="299" text-anchor="middle" class="body-b">Agent Skills</text>')
    p.append('  <text x="225" y="318" text-anchor="middle" class="small">in-repo (.agents/skills)</text>')

    # =========================================================================
    # MIDDLE PANEL: Dashed Zoom-in Box (x: 516 .. 1016, y: 20 .. 410)
    # =========================================================================
    p.append(f'  <rect x="516" y="20" width="500" height="390" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.8" stroke-dasharray="6,5"/>')

    # --- Top section: Agent-Native Design Principles ---
    p.append(f'  <rect x="530" y="32" width="472" height="114" rx="6" fill="{AMBER_BG}" stroke="{AMBER_BORDER}" stroke-width="1.8"/>')
    p.append('  <text x="766" y="54" text-anchor="middle" class="h3">Agent-Native Design Principles</text>')

    principles = [
        (542, 65, 218, 32, "Compact codebase (~6-7K)"),
        (772, 65, 218, 32, "No implicit indirection"),
        (542, 104, 218, 32, "AST-enforced layer guard"),
        (772, 104, 218, 32, "Task-specific agent skills"),
    ]
    for bx, by, bw, bh, txt in principles:
        p.append(f'  <rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="4" fill="#FFFDF5" stroke="{AMBER_BORDER}" stroke-width="1.3"/>')
        p.append(f'  <text x="{bx + bw/2}" y="{by + 21}" text-anchor="middle" class="body">{escape(txt)}</text>')

    # --- Middle section: End-to-End Multi-Stage Omni Inference ---
    p.append('  <text x="766" y="170" text-anchor="middle" class="h3">End-to-End Multi-Stage Omni Inference</text>')

    # Input box
    p.append(f'  <rect x="532" y="198" width="84" height="52" rx="4" fill="{BLUE_BOX}" stroke="{BLUE_BORDER}" stroke-width="1.5"/>')
    p.append('  <text x="574" y="220" text-anchor="middle" class="body-b">Omni</text>')
    p.append('  <text x="574" y="238" text-anchor="middle" class="small">Input</text>')

    # Orchestrator / Stages container
    p.append(f'  <rect x="636" y="182" width="250" height="90" rx="5" fill="{BLUE_BG}" stroke="{BLUE_BORDER}" stroke-width="1.6"/>')
    p.append('  <text x="761" y="200" text-anchor="middle" class="small" font-weight="700">Orchestrator &amp; Stages</text>')

    # Arrow Input -> ARStage (drawn above container so arrowhead is crisp)
    p.append(f'  <line x1="616" y1="226" x2="646" y2="226" stroke="{SLATE_STROKE}" stroke-width="1.8" marker-end="url(#arr-small)"/>')

    # Inner ARStage box
    p.append(f'  <rect x="648" y="208" width="90" height="36" rx="4" fill="{BLUE_BOX}" stroke="{BLUE_BORDER}" stroke-width="1.4"/>')
    p.append('  <text x="693" y="231" text-anchor="middle" class="body-b">ARStage</text>')

    # Arrow ARStage -> Diff/Gen
    p.append(f'  <line x1="738" y1="226" x2="764" y2="226" stroke="{SLATE_STROKE}" stroke-width="1.8" marker-end="url(#arr-small)"/>')

    # Inner Diff/Gen box
    p.append(f'  <rect x="768" y="208" width="106" height="36" rx="4" fill="{BLUE_BOX}" stroke="{BLUE_BORDER}" stroke-width="1.4"/>')
    p.append('  <text x="821" y="231" text-anchor="middle" class="body-b">Diff / Gen</text>')

    # Connector / Processor caption inside container
    p.append('  <text x="761" y="262" text-anchor="middle" class="tiny">Connector + StageProcessor (5 Modalities)</text>')

    # Arrow Orchestrator -> Output
    p.append(f'  <line x1="886" y1="224" x2="914" y2="224" stroke="{SLATE_STROKE}" stroke-width="1.8" marker-end="url(#arr-small)"/>')

    # Output box
    p.append(f'  <rect x="918" y="198" width="84" height="52" rx="4" fill="{BLUE_BOX}" stroke="{BLUE_BORDER}" stroke-width="1.5"/>')
    p.append('  <text x="960" y="220" text-anchor="middle" class="body-b">Omni</text>')
    p.append('  <text x="960" y="238" text-anchor="middle" class="small">Output</text>')

    # --- Bottom section: Dual Efficiency ---
    p.append('  <text x="582" y="340" text-anchor="middle" class="h3">Dual</text>')
    p.append('  <text x="582" y="360" text-anchor="middle" class="h3">Efficiency</text>')
    # Curly brace
    p.append(f'  <path d="M 642,292 Q 632,292 632,304 L 632,334 Q 632,344 622,344 Q 632,344 632,354 L 632,384 Q 632,396 642,396" fill="none" stroke="{SLATE_STROKE}" stroke-width="1.8"/>')

    # Serving Efficiency box
    p.append(f'  <rect x="650" y="290" width="352" height="48" rx="6" fill="{GREEN_BG}" stroke="{GREEN_BORDER}" stroke-width="1.6"/>')
    p.append('  <text x="826" y="311" text-anchor="middle" class="body-b">Serving Efficiency</text>')
    p.append('  <text x="826" y="329" text-anchor="middle" class="small">Low TTFT/TTFP via Async Chunk &amp; PagedKV</text>')

    # Agent-Task Efficiency box
    p.append(f'  <rect x="650" y="348" width="352" height="48" rx="6" fill="{GREEN_BG}" stroke="{GREEN_BORDER}" stroke-width="1.6"/>')
    p.append('  <text x="826" y="369" text-anchor="middle" class="body-b">Agent-Task Efficiency</text>')
    p.append('  <text x="826" y="387" text-anchor="middle" class="small">Fewer tokens, 3s CPU tiny-weight feedback</text>')

    # =========================================================================
    # RIGHT PANEL: AOI-Bench (x: 1034 .. 1360, y: 20 .. 410)
    # =========================================================================
    p.append(f'  <rect x="1034" y="20" width="326" height="390" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.8"/>')
    p.append('  <text x="1197" y="54" text-anchor="middle" class="h1">AOI-Bench</text>')
    p.append('  <text x="1197" y="88" text-anchor="middle" class="h3">Benchmark Setup</text>')

    # Task & Framework stacked pills
    p.append(f'  <rect x="1050" y="108" width="94" height="30" rx="6" fill="{PEACH_BG}" stroke="{PEACH_BORDER}" stroke-width="1.5"/>')
    p.append('  <text x="1097" y="128" text-anchor="middle" class="body">Task</text>')

    p.append(f'  <rect x="1050" y="144" width="94" height="30" rx="6" fill="#F8FAFC" stroke="{SLATE_STROKE}" stroke-width="1.5"/>')
    p.append('  <text x="1097" y="164" text-anchor="middle" class="body">Framework</text>')

    # Arrow -> Agent circular loop
    p.append(f'  <line x1="1144" y1="141" x2="1166" y2="141" stroke="{SLATE_STROKE}" stroke-width="1.8" marker-end="url(#arr-small)"/>')

    # Circular Agent loop at (1205, 141)
    p.append(f'  <path d="M 1180,126 A 29,29 0 0,1 1230,126" fill="none" stroke="#64748B" stroke-width="2.2" marker-end="url(#arr-small)"/>')
    p.append(f'  <path d="M 1230,156 A 29,29 0 0,1 1180,156" fill="none" stroke="#64748B" stroke-width="2.2" marker-end="url(#arr-small)"/>')
    p.append('  <text x="1205" y="146" text-anchor="middle" class="body-b">Agent</text>')

    # Arrow -> Metrics
    p.append(f'  <line x1="1240" y1="141" x2="1264" y2="141" stroke="{SLATE_STROKE}" stroke-width="1.8" marker-end="url(#arr-small)"/>')

    p.append(f'  <rect x="1268" y="124" width="76" height="34" rx="6" fill="#F8FAFC" stroke="{SLATE_STROKE}" stroke-width="1.5"/>')
    p.append('  <text x="1306" y="146" text-anchor="middle" class="body">Metrics</text>')

    # Task Categories
    p.append('  <text x="1197" y="220" text-anchor="middle" class="h3">Task Categories</text>')

    cats = [
        (240, "Q&A", "(understand)", PEACH_BG, PEACH_BORDER),
        (292, "Operate & Profile", "(TTFP / VRAM)", MINT_BG, MINT_BORDER),
        (344, "Add Model / Opt", "(extend)", LAV_BG, LAV_BORDER),
    ]
    for cy, title_txt, tag_txt, bg_c, bd_c in cats:
        p.append(f'  <rect x="1050" y="{cy}" width="174" height="36" rx="5" fill="{bg_c}" stroke="{bd_c}" stroke-width="1.6"/>')
        p.append(f'  <text x="1137" y="{cy + 23}" text-anchor="middle" class="body-b">{escape(title_txt)}</text>')
        p.append(f'  <text x="1236" y="{cy + 23}" text-anchor="start" class="body">{escape(tag_txt)}</text>')

    p.append("</svg>")
    return "\n".join(p)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    svg = build_agent_native_svg()
    svg_path = os.path.join(OUT_DIR, "nano_omni_agent_native.svg")
    png_path = os.path.join(OUT_DIR, "nano_omni_agent_native.png")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg)
    cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=png_path, scale=2.0)
    print(f"Generated {png_path}")


if __name__ == "__main__":
    main()

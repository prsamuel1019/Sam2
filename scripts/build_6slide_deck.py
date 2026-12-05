"""Build a modern, high-contrast, dark-themed 6-slide 16:9 technical pitch deck for ClashRoyale-RL (PS-AI-02)."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT_PPTX = ROOT / "ClashRoyale_RL_PS_AI_02_6Slide_Deck.pptx"

# Verified Local Image Assets
ASSET_ARENA = ROOT / "docs" / "assets" / "ppt_assets" / "arena_heatmap_diagram.png"
ASSET_NET = ROOT / "docs" / "assets" / "ppt_assets" / "network_diagram.png"
ASSET_DASH = ROOT / "docs" / "assets" / "ppt_assets" / "live_dashboard_mockup.png"
ASSET_BASE = ROOT / "logs" / "baseline_comparison.png"
ASSET_CURVE = ROOT / "logs" / "training_curves.png"

# Color Palette (Modern Dark UI: Deep Slate-Navy + Electric Blue + Gold)
BG_DARK = RGBColor(0x0F, 0x17, 0x2A)       # #0F172A
CARD_BG = RGBColor(0x1E, 0x29, 0x3B)       # #1E293B
CARD_INSET = RGBColor(0x13, 0x1C, 0x31)    # #131C31
BORDER_SLATE = RGBColor(0x33, 0x41, 0x55)  # #334155

BLUE = RGBColor(0x3B, 0x82, 0xF6)          # #3B82F6 Electric Blue
GOLD = RGBColor(0xFD, 0xE0, 0x47)          # #FDE047 Gold
EMERALD = RGBColor(0x10, 0xB9, 0x81)       # #10B981 Emerald
CYAN = RGBColor(0x06, 0xB6, 0xD4)          # #06B6D4 Cyan
CRIMSON = RGBColor(0xEF, 0x44, 0x44)       # #EF4444 Crimson

TEXT_WHITE = RGBColor(0xF8, 0xFA, 0xFC)    # #F8FAFC
TEXT_LIGHT = RGBColor(0xCB, 0xD5, 0xE1)    # #CBD5E1
TEXT_MUTED = RGBColor(0x94, 0xA3, 0xB8)    # #94A3B8

FONT_MAIN = "Segoe UI"


def set_bg(slide, color: RGBColor = BG_DARK) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left: float, top: float, width: float, height: float,
             fill_color: RGBColor, border_color: RGBColor | None = None,
             border_pt: float = 1.0, rounded: bool = True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def add_pill(slide, left: float, top: float, width: float, height: float,
             text: str, bg_color: RGBColor, text_color: RGBColor = BG_DARK,
             font_size: float = 9.5, border_color: RGBColor | None = None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    if len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.5
    shp.fill.solid()
    shp.fill.fore_color.rgb = bg_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(1.0)
    else:
        shp.line.fill.background()
    tf = shp.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT_MAIN
    r.font.size = Pt(font_size)
    r.font.bold = True
    r.font.color.rgb = text_color
    return shp


def add_text(slide, left: float, top: float, width: float, height: float,
             text: str, font_size: float = 12, color: RGBColor = TEXT_WHITE,
             bold: bool = False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = 1.15
    r = p.add_run()
    r.text = text
    r.font.name = FONT_MAIN
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def add_bullets(slide, left: float, top: float, width: float, height: float,
                items: list[tuple[str, str]], font_size: float = 11.2,
                bullet_color: RGBColor = BLUE, space_after: float = 5.5,
                bullet_char: str = "▸ "):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.14

        rb = p.add_run()
        rb.text = bullet_char
        rb.font.name = FONT_MAIN
        rb.font.size = Pt(font_size)
        rb.font.bold = True
        rb.font.color.rgb = bullet_color

        if lead:
            rl = p.add_run()
            rl.text = lead + " "
            rl.font.name = FONT_MAIN
            rl.font.size = Pt(font_size)
            rl.font.bold = True
            rl.font.color.rgb = TEXT_WHITE

        rt = p.add_run()
        rt.text = body
        rt.font.name = FONT_MAIN
        rt.font.size = Pt(font_size)
        rt.font.color.rgb = TEXT_LIGHT
    return tb


def add_chrome(slide, slide_num: int, tag: str, title: str, subtitle: str,
               accent: RGBColor = BLUE) -> None:
    set_bg(slide)
    add_rect(slide, 0, 0, 13.333, 0.06, accent, rounded=False)
    add_pill(slide, 0.50, 0.22, 2.75, 0.27, tag, CARD_BG, accent, font_size=9.5, border_color=BORDER_SLATE)
    add_text(slide, 0.50, 0.53, 12.33, 0.44, title, font_size=22, color=TEXT_WHITE, bold=True)
    add_text(slide, 0.50, 0.96, 12.33, 0.30, subtitle, font_size=12, color=TEXT_MUTED, bold=False)
    add_rect(slide, 0.50, 1.30, 12.33, 0.015, BORDER_SLATE, rounded=False)

    # Footer
    add_rect(slide, 0.50, 7.12, 12.33, 0.01, BORDER_SLATE, rounded=False)
    add_text(slide, 0.50, 7.16, 9.5, 0.26,
             "ClashRoyale-RL (PS-AI-02)  ·  Team EXODUS  ·  690,183-Param Blank-Weight Agent",
             font_size=9.0, color=TEXT_MUTED)
    add_text(slide, 11.4, 7.16, 1.43, 0.26, f"{slide_num} / 6",
             font_size=9.5, color=GOLD, bold=True, align=PP_ALIGN.RIGHT)


def add_card(slide, left: float, top: float, width: float, height: float,
             accent: RGBColor, title: str, badge: str | None = None,
             bg: RGBColor = CARD_BG, title_size: float = 13.5):
    add_rect(slide, left, top, width, height, bg, BORDER_SLATE, border_pt=1.0, rounded=True)
    add_rect(slide, left + 0.02, top + 0.02, width - 0.04, 0.055, accent, rounded=False)
    if badge:
        add_pill(slide, left + 0.16, top + 0.16, min(width - 0.32, 2.65), 0.23,
                 badge, CARD_INSET, accent, font_size=8.8)
        add_text(slide, left + 0.16, top + 0.44, width - 0.32, 0.34,
                 title, font_size=title_size, color=TEXT_WHITE, bold=True)
    else:
        add_text(slide, left + 0.16, top + 0.16, width - 0.32, 0.34,
                 title, font_size=title_size, color=TEXT_WHITE, bold=True)


def build_presentation() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1 — TITLE & PROBLEM STATEMENT
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1)
    add_rect(s1, 0, 0, 13.333, 0.07, BLUE, rounded=False)

    # Top badge + Hero Title
    add_pill(s1, 0.50, 0.28, 3.85, 0.30, "TRACK PS-AI-02  ·  TEAM EXODUS",
             CARD_BG, GOLD, font_size=10, border_color=BLUE)
    add_text(s1, 0.50, 0.68, 12.33, 0.52,
             "ClashRoyale-RL (PS-AI-02): Autonomous Real-Time Game AI From Scratch",
             font_size=24.5, color=TEXT_WHITE, bold=True)
    add_text(s1, 0.50, 1.20, 12.33, 0.34,
             "690,183-Parameter Spatial-Scalar Actor-Critic  |  Zero Pre-Trained Weights  |  Live Arena & Heatmap Dashboard",
             font_size=13, color=BLUE, bold=True)

    # 4 KPI Metric Pills
    kpis = [
        ("690,183", "Trainable Params (<10M Cap)", BLUE),
        ("100% Blank", "Orthogonal Init From Scratch", GOLD),
        ("~3.1 ms", "Inference Latency (18×32 Grid)", EMERALD),
        ("110 Cards", "Tournament Standard (Lv 11)", CYAN),
    ]
    for i, (val, lbl, col) in enumerate(kpis):
        kx = 0.50 + i * 3.12
        add_rect(s1, kx, 1.68, 2.95, 0.88, CARD_INSET, BORDER_SLATE, border_pt=1.0, rounded=True)
        add_rect(s1, kx, 1.68, 0.07, 0.88, col, rounded=False)
        add_text(s1, kx + 0.18, 1.75, 2.65, 0.38, val, font_size=20, color=col, bold=True)
        add_text(s1, kx + 0.18, 2.16, 2.65, 0.30, lbl, font_size=10.5, color=TEXT_LIGHT)

    # Left Column: Challenge + Project Goal
    add_card(s1, 0.50, 2.76, 5.85, 2.05, CRIMSON, "The Real-Time Strategy Challenge", "PROBLEM STATEMENT")
    add_text(s1, 0.66, 3.60, 5.53, 1.08,
             "Real-time strategy games like Clash Royale require split-second tactical decisions over an 18×32 spatial grid, "
             "strict elixir resource management (0–10 elixir, 2x overtime), and counter-play across 110 unique cards.",
             font_size=12, color=TEXT_LIGHT)

    add_card(s1, 0.50, 4.96, 5.85, 1.68, EMERALD, "Project Goal", "MISSION")
    add_text(s1, 0.66, 5.76, 5.53, 0.78,
             "Deliver an end-to-end, reproducible, secure, and accessible autonomous agent that learns winning macro/micro "
             "strategy and streams live 18×32 placement heatmaps at ~3.1 ms per inference.",
             font_size=11.5, color=TEXT_LIGHT)

    # Right Column: 3 Hard Constraints
    add_card(s1, 6.55, 2.76, 6.28, 3.88, GOLD, "Three Hard Hackathon Constraints", "STRICT COMPLIANCE")
    constraints = [
        ("01 / PARAMETER BUDGET", "Strictly <10M Trainable Parameters",
         "No heavy foundation models or external LLM/AI APIs. ClashPolicyNet uses 690,183 params (6.9% of cap).", BLUE),
        ("02 / ZERO PRE-TRAINING", "100% Blank Random Orthogonal Init",
         "Zero pre-trained gameplay policies. Learned purely from scratch via BC warm-start + Masked PPO.", GOLD),
        ("03 / LIVE EXPLAINABILITY", "Real-Time Windows/Android Execution",
         "Runs live on Google Play Games PC, BlueStacks, and LDPlayer with transparent 18×32 heatmap telemetry.", EMERALD),
    ]
    for i, (tag_c, head_c, desc_c, col_c) in enumerate(constraints):
        cy = 3.64 + i * 0.98
        add_rect(s1, 6.73, cy, 5.92, 0.86, CARD_INSET, BORDER_SLATE, border_pt=0.9, rounded=True)
        add_rect(s1, 6.73, cy, 0.06, 0.86, col_c, rounded=False)
        add_text(s1, 6.90, cy + 0.06, 2.10, 0.22, tag_c, font_size=8.5, color=col_c, bold=True)
        add_text(s1, 9.00, cy + 0.05, 3.55, 0.24, head_c, font_size=11.5, color=TEXT_WHITE, bold=True)
        add_text(s1, 6.90, cy + 0.30, 5.65, 0.50, desc_c, font_size=10.3, color=TEXT_LIGHT)

    # Team Footer Bar
    add_rect(s1, 0.50, 6.80, 12.33, 0.44, CARD_BG, BORDER_SLATE, border_pt=1.0, rounded=True)
    add_text(s1, 0.68, 6.87, 10.6, 0.30,
             "Team EXODUS:  SANJAY B L  ·  MURALI KRISHNA R  ·  SABARISH P  ·  AVINASH RAJA S  ·  P R SAMUEL",
             font_size=10.5, color=TEXT_LIGHT, bold=True)
    add_text(s1, 11.4, 6.87, 1.25, 0.30, "1 / 6", font_size=10, color=GOLD, bold=True, align=PP_ALIGN.RIGHT)

    # =========================================================================
    # SLIDE 2 — SOLUTION APPROACH (2-STAGE BC -> PPO + LIVE BRIDGE)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_chrome(
        s2, 2, "02 / SOLUTION APPROACH",
        "Solution Approach: Hybrid Two-Stage Learning & Real-Time Vision-Action Loop",
        "Combining Behavioral Cloning Warm-Start, Masked PPO Self-Play, and Live Computer Vision",
        accent=BLUE,
    )

    # Left 2x2 Grid of Solution Cards
    s2_cards = [
        (0.50, 1.48, 4.35, 2.70, BLUE, "Headless 18×32 Simulator", "SRC/ENV/CR_SIM.PY & SIM/", [
            ("110 Cards (Lv 11):", "All Clash Royale cards from data/cards_enriched.json at Tournament Standard."),
            ("Full Mechanics:", "Modular physics, combat targeting, elixir regen, spells, and crown/tiebreaker rules."),
            ("7 Opponent Modes:", "curriculum, self_play, bridge_spam, heavy_push, balanced, random, noop."),
        ]),
        (5.00, 1.48, 4.35, 2.70, GOLD, "Two-Stage Training Pipeline", "FROM-SCRATCH LEARNING", [
            ("Stage 1 — BC (train_bc.py):", "Supervised warm-start from sim/human demos for legal combos & lane defense."),
            ("Stage 2 — Masked PPO (train_ppo.py):", "Clipped PPO with GAE, truncation bootstrapping, and auxiliary BC loss."),
            ("High-Speed Rollouts:", "Curriculum self-play trained for 79,872+ timesteps at ~394 SPS."),
        ]),
        (0.50, 4.32, 4.35, 2.64, EMERALD, "Patience & Action Masking", "FACTORED ACTION SPACE", [
            ("5 Card Actions:", "4 playable hand slots + explicit WAIT action for elixir patience."),
            ("576 Spatial Tiles:", "Full 18×32 arena grid masked dynamically by current elixir & deployable halves."),
            ("Zero Illegal Drops:", "Prevents unaffordable plays and enforces tower-unlock rules."),
        ]),
        (5.00, 4.32, 4.35, 2.64, CYAN, "Live Game Bridge", "SRC/LIVE/ VISION-ACTION", [
            ("Screen Capture:", "Captures live playfield via mss/Win32 on PC or emulator windows."),
            ("OpenCV Extraction:", "HSV/template matching builds exact 12×32×18 grid + 52 scalar features."),
            ("Calibrated Control:", "Executes calibrated Win32 (Google Play Games) and ADB (BlueStacks/LDPlayer) taps."),
        ]),
    ]
    for x, y, w, h, col, title, badge, items in s2_cards:
        add_card(s2, x, y, w, h, col, title, badge, title_size=13)
        add_bullets(s2, x + 0.14, y + 0.84, w - 0.28, h - 0.92, items, font_size=10.5, bullet_color=col, space_after=5)

    # Right Column: Arena Heatmap Diagram
    add_rect(s2, 9.50, 1.48, 3.33, 5.48, CARD_INSET, BORDER_SLATE, border_pt=1.0, rounded=True)
    if ASSET_ARENA.exists():
        s2.shapes.add_picture(str(ASSET_ARENA), Inches(9.62), Inches(1.56), height=Inches(4.92))
    add_text(s2, 9.60, 6.52, 3.13, 0.38, "Shared 18×32 Arena Grid & Dynamic Mask",
             font_size=9.5, color=GOLD, bold=True, align=PP_ALIGN.CENTER)

    # =========================================================================
    # SLIDE 3 — SYSTEM ARCHITECTURE & TECH STACK
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_chrome(
        s3, 3, "03 / ARCHITECTURE & TECH STACK",
        "System Architecture & Tech Stack",
        "Compact 690K Spatial-Scalar Actor-Critic + Modular FastAPI/WebSocket Pipeline",
        accent=CYAN,
    )

    # Left: 3-Stage Architecture Flow Cards
    arch_steps = [
        ("1. State Encoder (12×32×18 Grid + 52 Scalars)", BLUE,
         "Spatial Conv2D Backbone + AdaptiveAvgPool2d (256-dim) + Scalar MLP (128-dim) → Joint Fusion (256-dim)."),
        ("2. Dual Policy & Value Heads (690,183 Params; <10M Guard)", GOLD,
         "• Card Head: 5 logits (4 cards + WAIT) with legal elixir masking\n"
         "• Spatial Tile Decoder: Card-conditioned 32-dim embedding + feature map → 18×32 (576-tile) heatmap\n"
         "• Value Head: Scalar state-value estimate V(s) for GAE advantage computation"),
        ("3. Live & Sim Streaming Engine", EMERALD,
         "Inference offloaded to worker threads (asyncio.to_thread) with bounded checkpoint LRU cache."),
    ]
    y_cursor = 1.44
    heights = [0.94, 1.62, 0.86]
    for (title_a, col_a, body_a), h_a in zip(arch_steps, heights):
        add_rect(s3, 0.50, y_cursor, 6.15, h_a, CARD_BG, BORDER_SLATE, border_pt=1.0, rounded=True)
        add_rect(s3, 0.50, y_cursor, 0.07, h_a, col_a, rounded=False)
        add_text(s3, 0.68, y_cursor + 0.07, 5.85, 0.28, title_a, font_size=11.0, color=col_a, bold=True)
        add_text(s3, 0.68, y_cursor + 0.36, 5.85, h_a - 0.42, body_a, font_size=10.1, color=TEXT_LIGHT)
        y_cursor += h_a + 0.10

    # Bottom-left: Tech Stack Card
    add_card(s3, 0.50, 5.16, 6.15, 1.82, CYAN, "End-to-End Tech Stack", None, bg=CARD_INSET, title_size=12.5)
    stack_items = [
        ("Core AI/ML:", "Python 3.11+, PyTorch (Conv2D + MLP Actor-Critic), Gymnasium, NumPy"),
        ("CV & Control:", "OpenCV, mss, Win32 ctypes (Google Play Games PC), ADB (BlueStacks/LDPlayer)"),
        ("Backend:", "FastAPI, Uvicorn (WebSockets), Pydantic v2"),
        ("Frontend & A11y:", "Vanilla ES Modules (JSDoc @ts-check), HTML5 Canvas 2D, WCAG 2.1 AA ARIA"),
    ]
    add_bullets(s3, 0.64, 5.58, 5.88, 1.34, stack_items, font_size=9.8, bullet_color=CYAN, space_after=4.0)

    # Right: Primary Network Diagram + Inset Arena Diagram
    add_rect(s3, 6.82, 1.46, 6.01, 3.42, CARD_INSET, BLUE, border_pt=1.1, rounded=True)
    if ASSET_NET.exists():
        s3.shapes.add_picture(str(ASSET_NET), Inches(6.92), Inches(1.54), width=Inches(5.81))

    add_rect(s3, 6.82, 5.00, 6.01, 1.98, CARD_INSET, BORDER_SLATE, border_pt=1.0, rounded=True)
    if ASSET_ARENA.exists():
        s3.shapes.add_picture(str(ASSET_ARENA), Inches(7.00), Inches(5.06), height=Inches(1.86))
    add_text(s3, 8.35, 5.14, 4.35, 1.68,
             "Spatial-Scalar Alignment\n\n• 690,183 Total Parameters\n• Runtime ValueError guard <10M\n• Shared 12×32×18 grid between\n  Simulator & Live OpenCV Bridge",
             font_size=10.8, color=TEXT_LIGHT)

    # =========================================================================
    # SLIDE 4 — WHY OUR SOLUTION IS BETTER: WIN RATES & BENCHMARK STATISTICS
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_chrome(
        s4, 4, "04 / BENCHMARKS & PROOF OF LEARNING",
        "Why Our Solution Is Better: Quantitative Benchmarks & Proof of Learning",
        "100% Best-Checkpoint Win Rate  |  3.10 ms Inference  |  14.5× Smaller Than 10M Budget",
        accent=GOLD,
    )

    # Top-Left: Verified Table (logs/baseline_eval.json, 15 episodes each)
    add_text(s4, 0.50, 1.38, 6.80, 0.28,
             "Verified Benchmarks — logs/baseline_eval.json (15 Episodes Each)",
             font_size=11.5, color=GOLD, bold=True)

    rows, cols_n = 7, 6
    tbl_shp = s4.shapes.add_table(rows, cols_n, Inches(0.50), Inches(1.68), Inches(6.85), Inches(2.55))
    tbl = tbl_shp.table
    widths = [Inches(1.85), Inches(0.95), Inches(1.05), Inches(1.05), Inches(1.10), Inches(0.85)]
    for idx, w in enumerate(widths):
        tbl.columns[idx].width = w

    headers = ["Agent / Checkpoint", "Win Rate", "W - L", "Mean Rwd", "Crowns", "Latency"]
    data_rows = [
        ["Epoch 1 (Untrained)", "26.7%", "4 - 11", "-8.992", "0.87 - 2.07", "3.09 ms"],
        ["Random Baseline", "40.0%", "6 - 9", "-1.975", "1.27 - 1.47", "0.00 ms"],
        ["Final PPO", "73.3%", "11 - 4", "+4.568", "1.67 - 0.87", "3.07 ms"],
        ["Imitation (BC)", "80.0%", "12 - 3", "+9.279", "2.07 - 0.87", "3.11 ms"],
        ["Scripted Bot", "93.3%", "14 - 1", "+17.901", "2.40 - 0.27", "0.00 ms"],
        ["Best PPO (Ours)", "100.0%", "15 - 0", "+14.184", "2.20 - 0.33", "3.10 ms"],
    ]
    for c_i, h in enumerate(headers):
        cell = tbl.cell(0, c_i)
        cell.fill.solid()
        cell.fill.fore_color.rgb = BLUE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if c_i > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.name = FONT_MAIN
        r.font.size = Pt(9.5)
        r.font.bold = True
        r.font.color.rgb = BG_DARK

    for r_i, r_vals in enumerate(data_rows, start=1):
        is_best = (r_i == 6)
        for c_i, val in enumerate(r_vals):
            cell = tbl.cell(r_i, c_i)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0x06, 0x4E, 0x3B) if is_best else (CARD_BG if r_i % 2 == 1 else CARD_INSET)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_i > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MAIN
            r.font.size = Pt(9.5)
            r.font.bold = is_best or (c_i == 0)
            r.font.color.rgb = GOLD if is_best else (TEXT_WHITE if c_i == 0 else TEXT_LIGHT)

    # Bottom-Left: Key Differentiators Card
    add_card(s4, 0.50, 4.38, 6.85, 2.60, EMERALD, "Key Differentiators (Why Ours Wins)", "SCIENTIFIC PROOF")
    diffs = [
        ("+73.3% Jump Over Epoch 1:", "Genuine from-scratch learning (26.7% → 100.0% win rate)."),
        ("Beats Scripted Bots (100.0% vs 93.3%):", "Adaptive WAIT patience & counters beat rigid rules."),
        ("Ultra-Compact & Fast:", "690,183 params (6.9% of 10M cap) at 3.10 ms/step (~322 Hz throughput)."),
        ("Multi-Seed Scientific Rigor:", "src/train/ablation.py with 95% Wilson score confidence intervals."),
    ]
    add_bullets(s4, 0.66, 5.20, 6.53, 1.72, diffs, font_size=10.5, bullet_color=GOLD, space_after=4.5)

    # Right Column: Two Embedded Charts
    add_rect(s4, 7.52, 1.44, 5.31, 2.68, CARD_INSET, BORDER_SLATE, border_pt=1.0, rounded=True)
    if ASSET_BASE.exists():
        s4.shapes.add_picture(str(ASSET_BASE), Inches(7.60), Inches(1.50), width=Inches(5.15))

    add_rect(s4, 7.52, 4.24, 5.31, 2.74, CARD_INSET, BORDER_SLATE, border_pt=1.0, rounded=True)
    if ASSET_CURVE.exists():
        s4.shapes.add_picture(str(ASSET_CURVE), Inches(7.60), Inches(4.32), width=Inches(5.15))

    # =========================================================================
    # SLIDE 5 — LIVE ACCESSIBLE WAR ROOM DASHBOARD & REAL-GAME BRIDGE
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_chrome(
        s5, 5, "05 / WAR ROOM DASHBOARD",
        "Live Accessible War Room Dashboard & Real-Time Explainability",
        "Real-Time 18×32 Placement Heatmap, Card Confidence Meters & Safe Live Control",
        accent=EMERALD,
    )

    # Left: Live Dashboard Mockup Image
    add_rect(s5, 0.50, 1.46, 7.35, 4.78, CARD_INSET, BLUE, border_pt=1.2, rounded=True)
    if ASSET_DASH.exists():
        s5.shapes.add_picture(str(ASSET_DASH), Inches(0.58), Inches(1.54), width=Inches(7.19))

    # Bottom-Left: Fail-Closed Safety Kill-Switch Banner
    add_rect(s5, 0.50, 6.34, 7.35, 0.66, CARD_BG, CRIMSON, border_pt=1.2, rounded=True)
    add_pill(s5, 0.64, 6.50, 2.15, 0.32, "FAIL-CLOSED KILL-SWITCH", CRIMSON, TEXT_WHITE, font_size=9.0)
    add_text(s5, 2.90, 6.42, 4.85, 0.50,
             "Live Win32/ADB clicking requires server env ALLOW_LIVE_CONTROL=1 + UI confirmation modal + per-session CSRF token.",
             font_size=10.2, color=TEXT_LIGHT)

    # Right Column: Dual-Mode & Explainability Cards
    add_card(s5, 8.02, 1.46, 4.81, 2.65, BLUE, "Dual-Mode Live Operations", "SIM & REAL-GAME MIRROR")
    add_bullets(s5, 8.18, 2.30, 4.49, 1.72, [
        ("AI Simulator Arena:", "Continuous headless matches vs. curriculum, self-play, bridge spam, heavy beatdown, or balanced at 0.5x–2.0x."),
        ("Real Clash Royale Mirror:", "Auto-detects live game window, mirrors units/towers/elixir, and calibrates slots (/api/capture_template)."),
    ], font_size=10.8, bullet_color=BLUE, space_after=8)

    add_card(s5, 8.02, 4.26, 4.81, 2.74, GOLD, "Full Tactical Explainability", "TRANSPARENT DECISIONS")
    add_bullets(s5, 8.18, 5.10, 4.49, 1.82, [
        ("18×32 Gold Heatmap:", "Live spatial placement probability overlay on the 9:16 arena canvas."),
        ("Card Confidence Meters:", "Real-time probabilities for 4 hand slots + WAIT with per-step latency log."),
        ("Dynamic 8-Card Deck Editor:", "Supports switching and testing across all 110 enriched cards."),
    ], font_size=10.8, bullet_color=GOLD, space_after=7)

    # =========================================================================
    # SLIDE 6 — ENGINEERING QUALITY, SECURITY, ACCESSIBILITY & ROADMAP
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_chrome(
        s6, 6, "06 / ENGINEERING RIGOR & ROADMAP",
        "Production-Grade Engineering Rigor & Future Roadmap",
        "Verified Security, 95.48% Branch Coverage & Zero WCAG 2.1 AA Violations",
        accent=BLUE,
    )

    # Top-Left: Security-First Design
    add_card(s6, 0.50, 1.46, 6.05, 2.68, CRIMSON, "Security-First Design", "BANDIT: 0  |  PIP-AUDIT: 0")
    add_bullets(s6, 0.66, 2.30, 5.73, 1.76, [
        ("Audited Subprocess:", "safe_proc.py (shell=False, strict regex) + Pydantic CalibrationSchema."),
        ("Model & Web Security:", "SHA-256 checkpoints (weights_only=True), strict CSP (zero innerHTML), CSRF, Origin/TrustedHost, rate limiting."),
        ("Hardened Container:", "Non-root read-only Docker; Bandit 0 issues & pip-audit 0 known vulns."),
    ], font_size=10.5, bullet_color=CRIMSON, space_after=6)

    # Top-Right: Testing & Code Quality
    add_card(s6, 6.78, 1.46, 6.05, 2.68, EMERALD, "Testing & Code Quality", "95.48% BRANCH COVERAGE")
    add_bullets(s6, 6.94, 2.30, 5.73, 1.76, [
        ("80 Automated Tests:", "Unit, Hypothesis property tests, hand-computed GAE, golden-master regression, and Playwright E2E."),
        ("Static Verification:", "Ruff & Mypy strict mode (0 issues across 52 source files)."),
        ("Complexity & Maintainability:", "Xenon complexity rank A (0 errors) across the entire codebase."),
    ], font_size=10.5, bullet_color=EMERALD, space_after=6)

    # Bottom-Left: WCAG 2.1 AA Accessibility
    add_card(s6, 0.50, 4.30, 6.05, 2.68, CYAN, "WCAG 2.1 AA Accessibility", "0 AXE-CORE VIOLATIONS")
    add_bullets(s6, 0.66, 5.14, 5.73, 1.76, [
        ("Zero Violations:", "0 axe-core WCAG 2.1 AA violations across both Simulator & Mirror modes."),
        ("Keyboard & Screen Reader:", "Alt+P / Alt+H shortcuts, manual ARIA tablist activation, and accessible top-5 heatmap table."),
        ("Inclusive Visuals:", "Color-blind unit shapes (Ally Circle vs. Enemy Diamond) & prefers-reduced-motion."),
    ], font_size=10.5, bullet_color=CYAN, space_after=6)

    # Bottom-Right: Future Roadmap
    add_card(s6, 6.78, 4.30, 6.05, 2.68, GOLD, "Future Roadmap", "SCALING & DISTRIBUTION")
    add_bullets(s6, 6.94, 5.14, 5.73, 1.76, [
        ("Opponent Card-Cycle Tracking:", "Expand live vision pipeline to track enemy 4-card rotation & elixir count."),
        ("Distributed GPU PPO:", "Scale to multi-GPU distributed PPO rollouts for deeper self-play mastery."),
        ("One-Click Releases:", "Publish pre-built Docker images & versioned GitHub Releases for instant judging."),
    ], font_size=10.5, bullet_color=GOLD, space_after=6)

    # Speaker Notes
    notes = [
        "Slide 1: Introduce ClashRoyale-RL (PS-AI-02) by Team EXODUS. Emphasize the 3 hard constraints: <10M params (690,183 used), 100% blank orthogonal init, and real-time Windows/Android execution at ~3.1 ms.",
        "Slide 2: Walk through the custom 110-card headless Gymnasium simulator, 2-stage BC -> Masked PPO training (79,872+ steps at ~394 SPS), explicit WAIT action, and OpenCV + Win32/ADB live bridge.",
        "Slide 3: Explain the 690,183-param spatial-scalar Actor-Critic architecture (Conv2D + Scalar MLP -> Card Head + Card-Conditioned 18x32 Tile Decoder + Value Head) and the FastAPI/WebSocket + WCAG 2.1 AA frontend stack.",
        "Slide 4: Highlight the verified baseline_eval.json benchmarks: Best PPO hits 100.0% win rate (15-0, +14.184 reward, 3.10 ms latency), beating Scripted Bot (93.3%) and jumping +73.3% from Epoch 1 (26.7%).",
        "Slide 5: Showcase the War Room Dashboard with dual modes (Simulator Arena & Real Clash Royale Mirror), 18x32 gold heatmap, card confidence meters, 110-card deck editor, and fail-closed ALLOW_LIVE_CONTROL=1 kill-switch.",
        "Slide 6: Close with engineering rigor: Bandit 0, pip-audit 0, 80 tests with 95.48% branch coverage, Mypy strict 0 issues across 52 files, Xenon rank A, 0 axe-core WCAG 2.1 AA violations, and roadmap.",
    ]
    for s, n in zip(prs.slides, notes):
        s.notes_slide.notes_text_frame.text = n

    prs.save(str(OUT_PPTX))
    return OUT_PPTX


if __name__ == "__main__":
    out = build_presentation()
    print(f"Saved 6-slide deck -> {out}")

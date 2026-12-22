#!/usr/bin/env python3
"""
Generate light & dark PNG diagrams and smooth animated GIFs for the inferrax README.
Matches GitHub's native light/dark surfaces (<picture> prefers-color-scheme) so every
asset renders crisply on both GitHub Web and the GitHub Mobile app.

Requires Pillow (`pip install pillow`) and macOS system fonts (Menlo / Helvetica Neue).
"""

from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent

FONT_MONO_REG = "/System/Library/Fonts/Menlo.ttc"
FONT_SANS = "/System/Library/Fonts/HelveticaNeue.ttc"


def mono(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    # Menlo.ttc: index 0 = Regular, index 1 = Bold
    return ImageFont.truetype(FONT_MONO_REG, size, index=1 if bold else 0)


def sans(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    # HelveticaNeue.ttc: index 0 = Regular, index 1 = Bold, index 10 = Medium
    return ImageFont.truetype(FONT_SANS, size, index=1 if bold else 0)


def ease_in_out(p: float) -> float:
    """CSS cubic-bezier(0.42, 0, 0.58, 1)."""
    p = max(0.0, min(1.0, p))
    lo, hi = 0.0, 1.0
    for _ in range(28):
        u = (lo + hi) * 0.5
        x = 3 * (1 - u) ** 2 * u * 0.42 + 3 * (1 - u) * u * u * 0.58 + u ** 3
        if x < p:
            lo = u
        else:
            hi = u
    u = (lo + hi) * 0.5
    return 3 * (1 - u) * u * u + u ** 3


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def blend_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    a = max(0.0, min(1.0, alpha))
    return (
        int(round(c1[0] * (1 - a) + c2[0] * a)),
        int(round(c1[1] * (1 - a) + c2[1] * a)),
        int(round(c1[2] * (1 - a) + c2[2] * a)),
    )


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# =============================================================================
# 1. Minimalist Logo (`docs/logo-{dark,light}.png`)
# =============================================================================
def build_logos() -> None:
    S = 2  # 2x supersampling
    W, H = 440, 108
    for mode in ("dark", "light"):
        img = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        ink = hex_rgb("#f0f6fc") if mode == "dark" else hex_rgb("#1f2328")
        accent = hex_rgb("#00e5ff") if mode == "dark" else hex_rgb("#0969da")
        accent2 = hex_rgb("#ff2a85") if mode == "dark" else hex_rgb("#8250df")

        # Geometric double-diamond / prism mark on the left
        cx, cy, r = 56 * S, 56 * S, 24 * S
        outer = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
        d.polygon(outer, outline=(*accent, 255), width=4 * S)
        ri = int(r * 0.45)
        inner = [(cx, cy - ri), (cx + ri, cy), (cx, cy + ri), (cx - ri, cy)]
        d.polygon(inner, fill=(*accent2, 255))

        f = sans(64 * S, bold=True)
        d.text((100 * S, 18 * S), "Inferrax", font=f, fill=(*ink, 255))
        small = img.resize((W, H), Image.Resampling.LANCZOS)
        small.save(OUT / f"logo-{mode}.png", optimize=True)


# =============================================================================
# 2. Animated Terminal Benchmark GIF (`docs/speedup-{dark,light}.gif`)
# =============================================================================
# Each slide: (title, unit, higher_is_better, [(label, value, highlight_kind, note)])
# highlight_kind: "primary", "secondary", "baseline"
SPEEDUP_SLIDES = [
    (
        "Qwen4-35B-A3B · coding decode (128 tok, M5 Max)",
        "tok/s",
        True,
        [
            ("inferrax + DFlash2", 274.9, "primary", "3.4× faster · 12.5 GiB"),
            ("inferrax greedy", 182.8, "secondary", "2.2× faster · 12.5 GiB"),
            ("Apple MLX 0.32.5", 81.5, "baseline", "baseline    · 19.7 GiB"),
            ("LM Studio Splash", 258.4, "muted", "3.2× faster · DFlash2 ref"),
        ],
    ),
    (
        "Qwen4-35B-A3B · chat decode (128 tok, M5 Max)",
        "tok/s",
        True,
        [
            ("inferrax + DFlash2", 227.5, "primary", "2.7× faster · 11.0 GiB"),
            ("inferrax greedy", 181.1, "secondary", "2.1× faster · 11.0 GiB"),
            ("Apple MLX 0.32.5", 84.9, "baseline", "baseline    · 19.7 GiB"),
            ("LM Studio Splash", None, "muted", "n/a on chat prompt"),
        ],
    ),
    (
        "Mistral 5 95B-A7B · decode speed (46.5 GiB on disk)",
        "tok/s",
        True,
        [
            ("inferrax 28G warm", 160.1, "primary", "2.7× faster · 25.0 GiB"),
            ("inferrax 19G M5 Pro", 91.1, "secondary", "1.6× faster · 23.2 GiB"),
            ("Apple MLX (omlx)", 58.8, "baseline", "baseline    · 42.6 GiB"),
            ("inferrax 16G tight", 52.8, "muted", "0.9× speed  · 20.3 GiB"),
        ],
    ),
    (
        "Mistral 5 95B-A7B · peak physical RAM (lower is better)",
        "GiB",
        False,
        [
            ("inferrax 19G M5 Pro", 23.2, "primary", "46% less RAM · 0 swap"),
            ("inferrax 28G warm", 25.0, "secondary", "41% less RAM · 0 swap"),
            ("Apple MLX full load", 42.6, "warn", "1.8× more    · +5.2G swap"),
            ("Checkpoint on disk", 46.6, "muted", "512 experts/layer"),
        ],
    ),
    (
        "Mistral 5 95B-A7B · on-load quantization (--quant + MTP)",
        "tok/s",
        True,
        [
            ("Int4-Row + MTP", 175.0, "primary", "1.7× vs BF16 · 2.3G shr"),
            ("NVFP4 + MTP", 171.1, "secondary", "1.6× vs BF16 · 2.4G shr"),
            ("MXFP4 + MTP", 160.1, "secondary", "1.5× vs BF16 · 2.3G shr"),
            ("BF16 + MTP", 103.7, "baseline", "baseline     · 9.0G shr"),
        ],
    ),
]

SPEEDUP_THEMES = {
    "dark": dict(
        bg="#151b23",
        border="#30363d",
        ink="#f0f6fc",
        dim="#8b949e",
        track="#21262d",
        primary="#00e5ff",
        secondary="#3fb950",
        baseline="#6e7681",
        muted="#484f58",
        warn="#f85149",
        accent_lbl="#58a6ff",
    ),
    "light": dict(
        bg="#f6f8fa",
        border="#d0d7de",
        ink="#1f2328",
        dim="#59636e",
        track="#eaeef2",
        primary="#0969da",
        secondary="#1a7f37",
        baseline="#8c959f",
        muted="#afb8c1",
        warn="#cf222e",
        accent_lbl="#0969da",
    ),
}


def build_speedup_gifs() -> None:
    S = 2
    W, H = 780, 214
    PAD = 24
    X0 = 204
    BAR_W = 240
    BAR_H = 17
    TITLE_Y = 26
    ROW_Y = 72
    LINE = 31

    f_title = mono(14 * S, bold=True)
    f_lbl = mono(13 * S, bold=False)
    f_lbl_b = mono(13 * S, bold=True)
    f_val = mono(12.5 * S, bold=True)
    f_note = mono(11.5 * S, bold=False)

    # Frame schedule: for each slide, 14 transition frames (0.45s) + 1 long hold frame (2.55s)
    # Using variable frame durations makes the GIF silky smooth AND ultra-compact (~180 KB)!
    TRANS_FRAMES = 14
    TRANS_MS = 35
    HOLD_MS = 2700

    for mode, th in SPEEDUP_THEMES.items():
        bg = hex_rgb(th["bg"])
        border = hex_rgb(th["border"])
        ink = hex_rgb(th["ink"])
        dim = hex_rgb(th["dim"])
        track = hex_rgb(th["track"])

        def kind_col(kind: str) -> tuple[int, int, int]:
            return hex_rgb(th[kind])

        def slide_ratios(idx: int) -> list[float]:
            rows = SPEEDUP_SLIDES[idx][3]
            mx = max(r[1] for r in rows if r[1] is not None)
            return [0.0 if r[1] is None else (r[1] / mx) for r in rows]

        frames: list[Image.Image] = []
        durations: list[int] = []

        n_slides = len(SPEEDUP_SLIDES)
        for s_idx in range(n_slides):
            prev_idx = (s_idx - 1) % n_slides
            r_prev = slide_ratios(prev_idx)
            r_cur = slide_ratios(s_idx)
            title, unit, _, rows = SPEEDUP_SLIDES[s_idx]

            # Transition frames + final hold frame
            steps = [(k / TRANS_FRAMES, TRANS_MS) for k in range(1, TRANS_FRAMES)] + [(1.0, HOLD_MS)]
            for raw_p, dur in steps:
                ep = ease_in_out(raw_p)
                text_alpha = ease_in_out(max(0.0, (raw_p - 0.25) / 0.75)) if raw_p < 1.0 else 1.0

                im = Image.new("RGB", (W * S, H * S), bg)
                d = ImageDraw.Draw(im)
                d.rounded_rectangle(
                    (1 * S, 1 * S, (W - 2) * S, (H - 2) * S),
                    radius=10 * S,
                    fill=bg,
                    outline=border,
                    width=1 * S,
                )

                # Slide indicator dots on top-right
                for di in range(n_slides):
                    dx = (W - PAD - (n_slides - 1 - di) * 14) * S
                    dy = (TITLE_Y + 7) * S
                    dc = kind_col("primary") if di == s_idx else border
                    rr = 3.5 * S if di == s_idx else 2.5 * S
                    d.ellipse((dx - rr, dy - rr, dx + rr, dy + rr), fill=dc)

                # Title
                d.text((PAD * S, TITLE_Y * S), title, font=f_title, fill=blend_rgb(bg, ink, text_alpha))

                # Subtle divider
                d.line(
                    ((PAD) * S, (TITLE_Y + 26) * S, (W - PAD) * S, (TITLE_Y + 26) * S),
                    fill=border,
                    width=1 * S,
                )

                for r_i, (label, val, kind, note) in enumerate(rows):
                    y = (ROW_Y + r_i * LINE) * S
                    is_hi = kind in ("primary", "secondary")
                    lbl_col = blend_rgb(bg, ink if is_hi else dim, text_alpha)
                    d.text(
                        (PAD * S, y),
                        label,
                        font=f_lbl_b if kind == "primary" else f_lbl,
                        fill=lbl_col,
                    )

                    # Bar track
                    d.rounded_rectangle(
                        (X0 * S, y + 1 * S, (X0 + BAR_W) * S, y + (BAR_H + 1) * S),
                        radius=3 * S,
                        fill=track,
                    )

                    # Animated bar length
                    frac = lerp(r_prev[r_i], r_cur[r_i], ep)
                    if frac > 0.005:
                        bw = max(4 * S, int(round(frac * BAR_W * S)))
                        bar_c = kind_col(kind)
                        d.rounded_rectangle(
                            (X0 * S, y + 1 * S, X0 * S + bw, y + (BAR_H + 1) * S),
                            radius=3 * S,
                            fill=bar_c,
                        )

                    # Numeric value + comparison note
                    vx = (X0 + BAR_W + 12) * S
                    if val is not None:
                        val_s = f"{val:5.1f} {unit}"
                        vc = blend_rgb(bg, kind_col(kind) if kind in ("primary", "warn") else ink, text_alpha)
                        d.text((vx, y), val_s, font=f_val, fill=vc)
                        d.text(
                            (vx + 96 * S, y + 1 * S),
                            note,
                            font=f_note,
                            fill=blend_rgb(bg, dim, text_alpha),
                        )
                    else:
                        d.text((vx, y + 1 * S), note, font=f_note, fill=blend_rgb(bg, dim, text_alpha))

                frames.append(im.resize((W, H), Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE, colors=96))
                durations.append(dur)

        frames[0].save(
            OUT / f"speedup-{mode}.gif",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )


# =============================================================================
# 3. Clean Lemma-Style Pipeline Diagram (`docs/pipeline-{dark,light}.png`)
# =============================================================================
def build_pipeline_pngs() -> None:
    S = 2
    W, H = 920, 520
    themes = {
        "dark": dict(
            canvas="#0d1117",
            card="#151b23",
            border="#30363d",
            ink="#f0f6fc",
            dim="#8b949e",
            kw="#ff7b72",
            fn="#d2a8ff",
            strc="#a5d6ff",
            num="#79c0ff",
            ok="#3fb950",
            arrow="#8b949e",
            accent="#00e5ff",
            pills={
                "disk": ("#30363d", "#c9d1d9"),
                "metal": ("#1f3a5f", "#58a6ff"),
                "slru": ("#133a2c", "#3fb950"),
                "spec": ("#3a1f5f", "#d2a8ff"),
            },
        ),
        "light": dict(
            canvas="#ffffff",
            card="#f6f8fa",
            border="#d0d7de",
            ink="#1f2328",
            dim="#57606a",
            kw="#cf222e",
            fn="#8250df",
            strc="#0a3069",
            num="#0550ae",
            ok="#1a7f37",
            arrow="#57606a",
            accent="#0969da",
            pills={
                "disk": ("#eaeef2", "#24292f"),
                "metal": ("#ddf4ff", "#0969da"),
                "slru": ("#dafbe1", "#1a7f37"),
                "spec": ("#fbefff", "#8250df"),
            },
        ),
    }

    f_hdr = sans(15 * S, bold=True)
    f_pill = mono(11 * S, bold=True)
    f_code = mono(12.5 * S, bold=False)
    f_sub = sans(12 * S, bold=False)
    f_arr = sans(12 * S, bold=False)

    for mode, th in themes.items():
        im = Image.new("RGB", (W * S, H * S), hex_rgb(th["canvas"]))
        d = ImageDraw.Draw(im)

        def draw_card(x: int, y: int, cw: int, ch: int, title: str, pill_txt: str, pill_key: str, code_lines: list[list[tuple[str, str]]], footer: str):
            d.rounded_rectangle(
                (x * S, y * S, (x + cw) * S, (y + ch) * S),
                radius=12 * S,
                fill=hex_rgb(th["card"]),
                outline=hex_rgb(th["border"]),
                width=1 * S,
            )
            # Header divider
            d.line(((x + 14) * S, (y + 38) * S, (x + cw - 14) * S, (y + 38) * S), fill=hex_rgb(th["border"]), width=1 * S)
            d.text(((x + 18) * S, (y + 11) * S), title, font=f_hdr, fill=hex_rgb(th["ink"]))
            # Pill
            pbg, pfg = th["pills"][pill_key]
            pw = max(62, len(pill_txt) * 8 + 20)
            px = x + cw - pw - 14
            d.rounded_rectangle((px * S, (y + 9) * S, (px + pw) * S, (y + 30) * S), radius=10 * S, fill=hex_rgb(pbg))
            tb = d.textbbox((0, 0), pill_txt, font=f_pill)
            tw = (tb[2] - tb[0])
            d.text((px * S + (pw * S - tw) // 2, (y + 13) * S), pill_txt, font=f_pill, fill=hex_rgb(pfg))

            cy = y + 52
            for segs in code_lines:
                cx = (x + 18) * S
                for txt, col_key in segs:
                    d.text((cx, cy * S), txt, font=f_code, fill=hex_rgb(th[col_key]))
                    bb = d.textbbox((0, 0), txt, font=f_code)
                    cx += (bb[2] - bb[0])
                cy += 21

            d.text(((x + 18) * S, (y + ch - 26) * S), footer, font=f_sub, fill=hex_rgb(th["dim"]))

        def arrow_h(x1: int, y: int, x2: int, top_lbl: str = "", bot_lbl: str = ""):
            c = hex_rgb(th["arrow"])
            d.line((x1 * S, y * S, x2 * S, y * S), fill=c, width=2 * S)
            d.polygon([(x2 * S, y * S), ((x2 - 8) * S, (y - 5) * S), ((x2 - 8) * S, (y + 5) * S)], fill=c)
            mx = (x1 + x2) // 2
            if top_lbl:
                tb = d.textbbox((0, 0), top_lbl, font=f_arr)
                d.text((mx * S - (tb[2] - tb[0]) // 2, (y - 20) * S), top_lbl, font=f_arr, fill=hex_rgb(th["accent"]))
            if bot_lbl:
                tb = d.textbbox((0, 0), bot_lbl, font=f_arr)
                d.text((mx * S - (tb[2] - tb[0]) // 2, (y + 7) * S), bot_lbl, font=f_arr, fill=c)

        def arrow_v(x: int, y1: int, y2: int, lbl1: str, lbl2: str = ""):
            c = hex_rgb(th["arrow"])
            d.line((x * S, y1 * S, x * S, y2 * S), fill=c, width=2 * S)
            d.polygon([(x * S, y2 * S), ((x - 5) * S, (y2 - 8) * S), ((x + 5) * S, (y2 - 8) * S)], fill=c)
            my = (y1 + y2) // 2
            d.text(((x + 12) * S, (my - 14) * S), lbl1, font=f_arr, fill=c)
            if lbl2:
                d.text(((x + 12) * S, (my + 2) * S), lbl2, font=f_arr, fill=hex_rgb(th["dim"]))

        # Card 1 (top-left): SafeTensors mmap + on-load requant
        draw_card(
            20, 20, 395, 200,
            "SafeTensors Checkpoint", "disk", "disk",
            [
                [("let ", "kw"), ("ckpt = ", "ink"), ("Checkpoint::open", "fn"), ("(dir)?;", "ink")],
                [("ckpt.", "ink"), ("set_target_quant", "fn"), ("(", "ink"), ("MXFP4", "num"), (");", "ink")],
                [("ckpt.", "ink"), ("set_expert_cache", "fn"), ("(", "ink"), ("19_456 MiB", "num"), (");", "ink")],
                [("// zero eager routed-expert load", "dim")],
                [("// shared weights: 4.3G -> 2.27G", "dim")],
            ],
            "46.55 GiB on disk · read-only mmap · zero Python",
        )

        # Card 2 (top-right): Route-only GPU pass + overlapped I/O
        draw_card(
            505, 20, 395, 200,
            "Route-Only Prefill & Overlap", "Metal 4.1", "metal",
            [
                [("phase 1: ", "kw"), ("route_topk", "fn"), ("(x) -> ", "ink"), ("10 / 512", "num"), (" ids", "ink")],
                [("async:   ", "kw"), ("prefetch_selected", "fn"), ("(missing_ids);", "ink")],
                [("phase 2: ", "kw"), ("gpu_attn_and_shared_ffn", "fn"), ("();", "ink")],
                [("// storage I/O hides behind GPU", "dim")],
                [("// 0.8 ms route · 55% stays cold", "dim")],
            ],
            "Only routed experts ever leave SSD",
        )

        # Card 3 (bottom-left): Bounded SLRU GPU Slab Pool
        draw_card(
            20, 290, 395, 205,
            "Bounded SLRU Expert Pool", "19 GiB cap", "slru",
            [
                [("shared_mxfp4 : ", "ink"), (" 2.27 GiB", "num"), (" (fixed)", "dim")],
                [("slru_slabs   : ", "ink"), ("19.00 GiB", "ok"), (" (hard bound)", "dim")],
                [("kv_fp16+gdp  : ", "ink"), (" 1.92 GiB", "num"), (" (rolling snaps)", "dim")],
                [("total_peak   : ", "kw"), ("23.19 GiB", "ok"), (" · 0 B swap", "ok")],
                [("// fits 32-36 GiB M5 Pro cleanly", "dim")],
            ],
            "Hot experts stay GPU-pinned · cold scans evicted safely",
        )

        # Card 4 (bottom-right): Metal 4.1 Kernels + Verified Speculation
        draw_card(
            505, 290, 395, 205,
            "Metal 4.1 NAX + Verified Spec", "DFlash2 / MTP", "spec",
            [
                [("prefill: ", "kw"), ("quant_nax_hyb_128x64", "fn"), ("()", "ink")],
                [("decode:  ", "kw"), ("quant_simt_q512", "fn"), ("(4-row SIMD)", "ink")],
                [("draft:   ", "kw"), ("propose_dflash2_or_mtp", "fn"), ("()", "ink")],
                [("verify:  ", "kw"), ("target_verify_rollback", "fn"), ("()", "ink")],
                [("// 91-160 tok/s 95B · 275 tok/s 35B", "ok")],
            ],
            "Target model stays 100% authoritative · bit-exact greedy",
        )

        arrow_h(417, 120, 502, "top_k routes", "mmap slices")
        arrow_v(217, 222, 287, "selected planes", "SLRU admission")
        arrow_v(702, 222, 287, "resident slab ptrs", "zero-copy bind")
        arrow_h(417, 392, 502, "GPU addresses", "1-CB dispatch")

        im.resize((W, H), Image.Resampling.LANCZOS).save(OUT / f"pipeline-{mode}.png", optimize=True)


# =============================================================================
# 4. Clean Light/Dark Stacked Memory Breakdown (`docs/memory-{dark,light}.png`)
# =============================================================================
def build_memory_pngs() -> None:
    S = 2
    W, H = 880, 385
    themes = {
        "dark": dict(
            bg="#151b23", border="#30363d", ink="#f0f6fc", dim="#8b949e",
            track="#21262d", grid="#262c36",
            shared="#d2a8ff", exp_warm="#00e5ff", exp_pro="#3fb950",
            kv="#d29922", mlx="#f85149", disk="#484f58", cap="#ff2a85",
            cap_bg="#2b1222",
        ),
        "light": dict(
            bg="#f6f8fa", border="#d0d7de", ink="#1f2328", dim="#57606a",
            track="#eaeef2", grid="#dde3ea",
            shared="#8250df", exp_warm="#0969da", exp_pro="#1a7f37",
            kv="#bf8700", mlx="#cf222e", disk="#8c959f", cap="#cf222e",
            cap_bg="#ffebe9",
        ),
    }

    rows = [
        ("Checkpoint on disk", [(46.55, "disk")], "46.6 GiB", "512 experts/layer"),
        ("Apple MLX (full load)", [(42.62, "mlx")], "42.6 GiB", "58.8 tok/s · +5.2G swap"),
        ("inferrax 28G warm", [(2.27, "shared"), (21.03, "exp_warm"), (1.65, "kv")], "25.0 GiB", "160.1 tok/s · 0 swap"),
        ("inferrax 19G (M5 Pro)", [(2.27, "shared"), (19.00, "exp_pro"), (1.92, "kv")], "23.2 GiB", "91.1 tok/s · -46% RAM"),
        ("inferrax 16G (tight)", [(2.27, "shared"), (16.00, "exp_pro"), (2.05, "kv")], "20.3 GiB", "52.8 tok/s · -52% RAM"),
        ("inferrax 12G (ultra)", [(2.27, "shared"), (12.00, "exp_pro"), (1.81, "kv")], "16.1 GiB", "25.5 tok/s · -62% RAM"),
    ]

    f_title = mono(14 * S, bold=True)
    f_sub = mono(11.5 * S, bold=False)
    f_lbl = mono(12.5 * S, bold=True)
    f_lbl_r = mono(12.5 * S, bold=False)
    f_val = mono(12.5 * S, bold=True)
    f_note = mono(11 * S, bold=False)
    f_cap = mono(10.5 * S, bold=True)

    for mode, th in themes.items():
        im = Image.new("RGB", (W * S, H * S), hex_rgb(th["bg"]))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((1 * S, 1 * S, (W - 2) * S, (H - 2) * S), radius=10 * S, fill=hex_rgb(th["bg"]), outline=hex_rgb(th["border"]), width=1 * S)
        d.text((24 * S, 20 * S), "Mistral 5 95B-A7B · peak physical memory vs 36 GiB M5 Pro ceiling", font=f_title, fill=hex_rgb(th["ink"]))

        # Legend
        lx = 24
        for col_k, name in [("shared", "MXFP4 shared (2.3G)"), ("exp_pro", "SLRU expert pool"), ("kv", "FP16 KV + GDP + arena"), ("mlx", "MLX full load")]:
            d.rounded_rectangle((lx * S, 48 * S, (lx + 11) * S, 59 * S), radius=2 * S, fill=hex_rgb(th[col_k]))
            d.text(((lx + 16) * S, 46 * S), name, font=f_note, fill=hex_rgb(th["dim"]))
            lx += len(name) * 7 + 34

        x0, bar_w, max_g = 208, 410, 50.0
        y_start = 104
        row_h = 40

        # Gridlines
        for tick in [0, 10, 20, 30, 40, 50]:
            gx = int(round((x0 + (tick / max_g) * bar_w) * S))
            d.line((gx, 88 * S, gx, (y_start + len(rows) * row_h) * S), fill=hex_rgb(th["grid"]), width=1 * S)
            lbl = f"{tick}G"
            tb = d.textbbox((0, 0), lbl, font=f_note)
            d.text((gx - (tb[2] - tb[0]) // 2, (y_start + len(rows) * row_h + 6) * S), lbl, font=f_note, fill=hex_rgb(th["dim"]))

        # 27 GiB M5 Pro default GPU wired ceiling line
        gx_cap = int(round((x0 + (27.0 / max_g) * bar_w) * S))
        for yy in range(96 * S, (y_start + len(rows) * row_h) * S, 10 * S):
            d.line((gx_cap, yy, gx_cap, min(yy + 5 * S, (y_start + len(rows) * row_h) * S)), fill=hex_rgb(th["cap"]), width=2 * S)
        cap_txt = "36G M5 Pro GPU cap (~27G)"
        tb = d.textbbox((0, 0), cap_txt, font=f_cap)
        cw = (tb[2] - tb[0]) + 16 * S
        d.rounded_rectangle((gx_cap - cw // 2, 72 * S, gx_cap + cw // 2, 92 * S), radius=5 * S, fill=hex_rgb(th["cap_bg"]), outline=hex_rgb(th["cap"]), width=1 * S)
        d.text((gx_cap - (tb[2] - tb[0]) // 2, 75 * S), cap_txt, font=f_cap, fill=hex_rgb(th["cap"]))

        for i, (label, segs, val_s, note) in enumerate(rows):
            y = (y_start + i * row_h) * S
            is_inf = label.startswith("inferrax")
            d.text((24 * S, y + 3 * S), label, font=f_lbl if is_inf else f_lbl_r, fill=hex_rgb(th["ink"] if is_inf else th["dim"]))
            d.rounded_rectangle((x0 * S, y + 2 * S, (x0 + bar_w) * S, y + 22 * S), radius=4 * S, fill=hex_rgb(th["track"]))
            cx = float(x0 * S)
            for sv, ck in segs:
                sw = (sv / max_g) * bar_w * S
                d.rounded_rectangle((int(round(cx)), y + 2 * S, int(round(cx + sw)), y + 22 * S), radius=3 * S, fill=hex_rgb(th[ck]))
                cx += sw
            vx = (x0 + bar_w + 14) * S
            vc = hex_rgb(th["mlx"] if "MLX" in label else (th["exp_pro"] if "19G" in label else th["ink"]))
            d.text((vx, y + 3 * S), val_s, font=f_val, fill=vc)
            d.text((vx + 76 * S, y + 4 * S), note, font=f_note, fill=hex_rgb(th["dim"]))

        im.resize((W, H), Image.Resampling.LANCZOS).save(OUT / f"memory-{mode}.png", optimize=True)


# =============================================================================
# 5. Animated Cyberpunk Live Terminal HUD GIF (`docs/hud-dark.gif`)
# =============================================================================
def build_hud_gif() -> None:
    S = 2
    W, H = 852, 386
    f_hdr = mono(11.5 * S, bold=True)
    f_txt = mono(10.5 * S, bold=False)
    f_txt_b = mono(10.5 * S, bold=True)
    f_sm = mono(9.5 * S, bold=False)

    bg = hex_rgb("#070b14")
    panel = hex_rgb("#0c1322")
    chrome = hex_rgb("#11192c")
    border = hex_rgb("#1e3a5f")
    border_hi = hex_rgb("#00b8d9")
    cyan = hex_rgb("#00f5ff")
    mag = hex_rgb("#ff2a85")
    green = hex_rgb("#00ff9c")
    violet = hex_rgb("#a855f7")
    amber = hex_rgb("#ffb800")
    white = hex_rgb("#f0f6fc")
    dim = hex_rgb("#7d8ea8")
    grid = hex_rgb("#1c2940")

    base_tps = [82, 91, 108, 128, 144, 152, 158, 160, 155, 162, 159, 164, 158, 160, 163, 159, 161, 157, 160, 165, 161, 158, 160, 162]
    frames: list[Image.Image] = []
    N = 18
    for f_idx in range(N):
        im = Image.new("RGB", (W * S, H * S), bg)
        d = ImageDraw.Draw(im)

        # Terminal window frame
        d.rounded_rectangle((1 * S, 1 * S, (W - 2) * S, (H - 2) * S), radius=10 * S, fill=bg, outline=border, width=1 * S)
        d.rounded_rectangle((1 * S, 1 * S, (W - 2) * S, 26 * S), radius=10 * S, fill=chrome)
        d.rectangle((1 * S, 16 * S, (W - 2) * S, 26 * S), fill=chrome)
        for idx_dot, dc in enumerate([hex_rgb("#ff3b5c"), amber, green]):
            cx = (16 + idx_dot * 16) * S
            d.ellipse((cx - 4 * S, 9 * S, cx + 4 * S, 17 * S), fill=dc)
        d.text((88 * S, 6 * S), "inferrax serve Mistral-Large-5-95B-A7B --quant mxfp4 --expert-cache-mib 19456 --cc 4", font=f_sm, fill=dim)

        # Header HUD
        d.rounded_rectangle((14 * S, 36 * S, (W - 14) * S, 88 * S), radius=6 * S, fill=panel, outline=border_hi, width=1 * S)
        d.text((24 * S, 44 * S), "INFERRAX", font=f_hdr, fill=cyan)
        d.text((90 * S, 44 * S), "v0.1.0", font=f_hdr, fill=mag)
        d.rounded_rectangle((142 * S, 43 * S, 212 * S, 59 * S), radius=3 * S, fill=cyan)
        d.text((149 * S, 45 * S), "METAL 4.1", font=f_sm, fill=bg)

        pulse_txt = ["◈ LIVE", "◇ LIVE", "◈ LIVE", "⟁ LIVE"][f_idx % 4]
        pulse_col = [green, cyan, green, mag][f_idx % 4]
        cur_tps = base_tps[(f_idx + 12) % len(base_tps)] + (f_idx % 3) * 0.4
        d.text((442 * S, 44 * S), pulse_txt, font=f_hdr, fill=pulse_col)
        d.text((500 * S, 44 * S), "http://127.0.0.1:8085", font=f_hdr, fill=white)
        d.rounded_rectangle((666 * S, 42 * S, 766 * S, 60 * S), radius=3 * S, fill=mag)
        d.text((676 * S, 45 * S), f"{cur_tps:5.1f} tok/s", font=f_sm, fill=white)
        d.text((776 * S, 45 * S), f"00:14:{20 + f_idx:02d}", font=f_sm, fill=cyan)
        d.text(
            (24 * S, 68 * S),
            "MODEL Mistral-Large-5-95B-A7B  QUANT mxfp4/auto  CTX 131,072  SPEC mtp(d=3)  KV fp16  SLOTS 1/4",
            font=f_sm,
            fill=dim,
        )

        # Dual waveform panels
        # Left: Throughput waveform
        d.rounded_rectangle((14 * S, 96 * S, 420 * S, 206 * S), radius=6 * S, fill=panel, outline=border, width=1 * S)
        d.text((24 * S, 103 * S), "◢ THROUGHPUT WAVEFORM", font=f_txt_b, fill=cyan)
        d.text((262 * S, 103 * S), f"{cur_tps:5.1f}  avg 151.4  pk:166", font=f_sm, fill=mag)
        gx0, gy0, gw, gh = 54, 122, 354, 62
        for frac, ylbl in [(0.0, "180"), (0.5, " 90"), (1.0, "  0")]:
            gy = int((gy0 + frac * gh) * S)
            d.line((gx0 * S, gy, (gx0 + gw) * S, gy), fill=grid, width=1 * S)
            d.text((24 * S, gy - 5 * S), ylbl, font=f_sm, fill=dim)
        # Rolling series
        pts = []
        n_pts = 16
        for i in range(n_pts):
            v = base_tps[(f_idx + i) % len(base_tps)] + math.sin((f_idx + i) * 0.7) * 3.5
            px = int((gx0 + (i / (n_pts - 1)) * gw) * S)
            py = int((gy0 + (1.0 - min(1.0, v / 180.0)) * gh) * S)
            pts.append((px, py))
        for i in range(len(pts) - 1):
            lc = cyan if i < len(pts) - 4 else mag
            d.line((pts[i], pts[i + 1]), fill=lc, width=2 * S)
        # Leading dot pulse
        lx, ly = pts[-1]
        d.ellipse((lx - 3 * S, ly - 3 * S, lx + 3 * S, ly + 3 * S), fill=mag)
        toks_out = 14820 + f_idx * 18
        d.text((24 * S, 190 * S), f"TOKENS OUT {toks_out:,}     REQUESTS 18", font=f_sm, fill=dim)

        # Right: Unified Memory & TTFT
        d.rounded_rectangle((432 * S, 96 * S, (W - 14) * S, 206 * S), radius=6 * S, fill=panel, outline=border, width=1 * S)
        d.text((442 * S, 103 * S), "◢ UNIFIED MEMORY & TTFT", font=f_txt_b, fill=green)
        d.text((718 * S, 103 * S), "23.1G  pk 23.2G", font=f_sm, fill=green)
        mx0 = 472
        for frac, ylbl in [(0.0, "26G"), (0.5, "13G"), (1.0, " 0G")]:
            gy = int((gy0 + frac * gh) * S)
            d.line((mx0 * S, gy, (mx0 + gw) * S, gy), fill=grid, width=1 * S)
            d.text((442 * S, gy - 5 * S), ylbl, font=f_sm, fill=dim)
        mpts = []
        mem_vals = [12, 16, 19.2, 21.1, 22.4, 22.9, 23.0, 23.1, 23.1, 23.1, 23.1, 23.2, 23.1, 23.1, 23.2, 23.1]
        for i, mv in enumerate(mem_vals):
            px = int((mx0 + (i / (len(mem_vals) - 1)) * gw) * S)
            py = int((gy0 + (1.0 - mv / 26.0) * gh) * S)
            mpts.append((px, py))
        for i in range(len(mpts) - 1):
            d.line((mpts[i], mpts[i + 1]), fill=green, width=2 * S)
        d.text((442 * S, 190 * S), "TTFT 166ms   ▁▂▁▁▂▁▁▁▂▁▁   0 B swap", font=f_sm, fill=green)

        # Subsystem Gauges
        d.rounded_rectangle((14 * S, 214 * S, (W - 14) * S, 270 * S), radius=6 * S, fill=panel, outline=border, width=1 * S)
        d.text((24 * S, 221 * S), "◢ SUBSYSTEM TELEMETRY", font=f_sm, fill=violet)
        d.text((24 * S, 237 * S), "EXPERTS ▰▰▰▰▰▰▰▰▰▰▰▰▱▱ 19.0/19.0 GiB  hit:96%", font=f_sm, fill=amber)
        d.text((426 * S, 237 * S), "PREFIX  ▰▰▰▰▰▰▰▰▰▰▰▱▱▱ 3/4 slots  184k tok saved", font=f_sm, fill=green)
        d.text((24 * S, 253 * S), "SPEC    ▰▰▰▰▰▰▰▰▰▱▱▱▱▱ 66.4%  2,140/3,223 (rep:0)", font=f_sm, fill=violet)
        d.text((426 * S, 253 * S), "UNIFIED ▰▰▰▰▰▱▱▱▱▱▱▱▱▱ 23.2/64.0 GiB  shr:2.3G", font=f_sm, fill=cyan)

        # Live Neural Stream
        d.rounded_rectangle((14 * S, 278 * S, (W - 14) * S, 362 * S), radius=6 * S, fill=panel, outline=border, width=1 * S)
        d.text((24 * S, 285 * S), "◢ LIVE NEURAL STREAM", font=f_sm, fill=mag)
        spin = ["◢", "◣", "◤", "◥"][f_idx % 4]
        live_out = 210 + f_idx * 14
        d.text((24 * S, 303 * S), f"{spin} STREAM  POST /v1/chat/completions  37,627 in (37,292⚡) → {live_out:>3} out  {cur_tps:5.1f} t/s  ⚡cache ◈think", font=f_sm, fill=cyan)
        d.text((24 * S, 321 * S), "23:58:14  200 POST /v1/chat/completions  37,292 in (36,800⚡) → 322 out  160.1 t/s  ttft 166ms ⚡cache ⚙tool", font=f_sm, fill=white)
        d.text((24 * S, 339 * S), "23:57:40  200 POST /v1/messages          22,760 in (22,748⚡) → 418 out  152.7 t/s  ttft 118ms ⚡cache ◈think", font=f_sm, fill=dim)

        d.text((20 * S, 368 * S), "OAI http://127.0.0.1:8085/v1  │  ANTHROPIC http://127.0.0.1:8085  │  Ctrl-C: detach & debrief", font=f_sm, fill=dim)

        frames.append(im.resize((W, H), Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE, colors=96))

    frames[0].save(
        OUT / "hud-dark.gif",
        save_all=True,
        append_images=frames[1:],
        duration=160,
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    build_logos()
    build_speedup_gifs()
    build_pipeline_pngs()
    build_memory_pngs()
    build_hud_gif()
    for p in sorted(OUT.glob("*")):
        if p.suffix in (".png", ".gif"):
            print(f"{p.name:24s} {p.stat().st_size / 1024:6.1f} KB")

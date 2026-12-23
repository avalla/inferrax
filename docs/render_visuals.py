#!/usr/bin/env python3
"""
Generate 2x Retina light & dark PNG diagrams and zero-dither animated GIFs for Inferrax.
Uses Apple SF Mono / SF Pro variable fonts, true 2x HiDPI output dimensions, and a single
deterministic global 256-color palette (dither=NONE) so every glyph and bar renders with
Retina screenshot crispness and zero GIF speckle on GitHub Web & Mobile.
"""

from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent

SF_MONO = "/System/Library/Fonts/SFNSMono.ttf"
SF_PRO = "/System/Library/Fonts/SFNS.ttf"


def mono(size: int, weight: str = "Regular") -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(SF_MONO, size)
    try:
        f.set_variation_by_name(weight)
    except Exception:
        pass
    return f


def sans(size: int, weight: str = "Regular") -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(SF_PRO, size)
    try:
        f.set_variation_by_name(weight)
    except Exception:
        pass
    return f


def ease_in_out(p: float) -> float:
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


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def blend_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    a = max(0.0, min(1.0, alpha))
    return (
        int(round(c1[0] * (1.0 - a) + c2[0] * a)),
        int(round(c1[1] * (1.0 - a) + c2[1] * a)),
        int(round(c1[2] * (1.0 - a) + c2[2] * a)),
    )


def build_global_palette(key_rgb_frames: list[Image.Image], forced_colors: list[tuple[int, int, int]]) -> Image.Image:
    """
    Build a crisp 256-color global palette with ZERO dithering.
    Starts with exact solid/ramp colors, then fills remaining slots from key frames
    via FASTOCTREE so anti-aliased SF Mono edges stay smooth with zero speckle.
    """
    # Stack sampled key frames into a palette sheet
    w = key_rgb_frames[0].width
    h = sum(f.height for f in key_rgb_frames)
    sheet = Image.new("RGB", (w, h))
    y = 0
    for f in key_rgb_frames:
        sheet.paste(f, (0, y))
        y += f.height

    # Reserve exact forced colors + smooth 6-step ramps
    unique: list[tuple[int, int, int]] = []
    seen = set()
    for c in forced_colors:
        if c not in seen:
            seen.add(c)
            unique.append(c)

    rem = max(32, 256 - len(unique))
    q = sheet.quantize(colors=rem, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    raw = q.getpalette() or []
    for i in range(0, min(len(raw), rem * 3), 3):
        c = (raw[i], raw[i + 1], raw[i + 2])
        if c not in seen and len(unique) < 256:
            seen.add(c)
            unique.append(c)
    while len(unique) < 256:
        unique.append((0, 0, 0))

    pal_img = Image.new("P", (1, 1))
    flat = []
    for r, g, b in unique[:256]:
        flat.extend([r, g, b])
    pal_img.putpalette(flat)
    return pal_img


def quantize_crisp(im: Image.Image, palette_img: Image.Image) -> Image.Image:
    """Map RGB frame onto global palette with ZERO dithering (no speckle, no crawl)."""
    return im.quantize(palette=palette_img, dither=Image.Dither.NONE)


# =============================================================================
# 1. 2x Retina Zero-Dither Animated Benchmark GIF (`docs/speedup-{dark,light}.gif`)
# =============================================================================
SPEEDUP_SLIDES = [
    (
        "Qwen4-35B-A3B · coding decode (128 tok, M5 Max)",
        "tok/s",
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
        [
            ("inferrax + DFlash2", 227.5, "primary", "2.7× faster · 12.5 GiB"),
            ("inferrax greedy", 181.1, "secondary", "2.1× faster · 11.0 GiB"),
            ("Apple MLX 0.32.5", 84.9, "baseline", "baseline    · 19.7 GiB"),
            ("LM Studio Splash", None, "muted", "n/a on chat prompt"),
        ],
    ),
    (
        "Mistral 5 95B-A7B · decode speed (46.5 GiB on disk)",
        "tok/s",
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
        canvas="#0d1117",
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
    ),
    "light": dict(
        canvas="#ffffff",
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
    ),
}


def build_speedup_gifs() -> None:
    # True 2x Retina output! Displayed at width="760" -> 2.0x native sharpness on Retina screens.
    S = 2
    W, H = 780, 224
    PAD = 26
    X0 = 208
    BAR_W = 240
    BAR_H = 18
    TITLE_Y = 26
    ROW_Y = 76
    LINE = 32

    f_title = mono(14 * S, "Semibold")
    f_lbl = mono(13 * S, "Regular")
    f_lbl_b = mono(13 * S, "Semibold")
    f_val = mono(13 * S, "Bold")
    f_note = mono(11.5 * S, "Regular")

    TRANS_FRAMES = 14
    TRANS_MS = 32
    HOLD_MS = 2700

    for mode, th in SPEEDUP_THEMES.items():
        canvas = hex_rgb(th["canvas"])
        bg = hex_rgb(th["bg"])
        border = hex_rgb(th["border"])
        ink = hex_rgb(th["ink"])
        dim = hex_rgb(th["dim"])
        track = hex_rgb(th["track"])

        def kind_col(k: str) -> tuple[int, int, int]:
            return hex_rgb(th[k])

        def slide_ratios(idx: int) -> list[float]:
            rows = SPEEDUP_SLIDES[idx][2]
            mx = max(r[1] for r in rows if r[1] is not None)
            return [0.0 if r[1] is None else (r[1] / mx) for r in rows]

        rgb_frames: list[Image.Image] = []
        hold_frames: list[Image.Image] = []
        durations: list[int] = []
        n_slides = len(SPEEDUP_SLIDES)

        for s_idx in range(n_slides):
            prev_idx = (s_idx - 1) % n_slides
            r_prev = slide_ratios(prev_idx)
            r_cur = slide_ratios(s_idx)
            title, unit, rows = SPEEDUP_SLIDES[s_idx]

            steps = [(k / TRANS_FRAMES, TRANS_MS) for k in range(1, TRANS_FRAMES)] + [(1.0, HOLD_MS)]
            for raw_p, dur in steps:
                ep = ease_in_out(raw_p)
                text_alpha = ease_in_out(max(0.0, (raw_p - 0.25) / 0.75)) if raw_p < 1.0 else 1.0

                im = Image.new("RGB", (W * S, H * S), canvas)
                d = ImageDraw.Draw(im)
                d.rounded_rectangle(
                    (1 * S, 1 * S, (W - 2) * S, (H - 2) * S),
                    radius=11 * S,
                    fill=bg,
                    outline=border,
                    width=1 * S,
                )

                # Slide dots top-right
                for di in range(n_slides):
                    dx = (W - PAD - (n_slides - 1 - di) * 14) * S
                    dy = (TITLE_Y + 8) * S
                    dc = kind_col("primary") if di == s_idx else border
                    rr = 3.5 * S if di == s_idx else 2.5 * S
                    d.ellipse((dx - rr, dy - rr, dx + rr, dy + rr), fill=dc)

                d.text((PAD * S, TITLE_Y * S), title, font=f_title, fill=blend_rgb(bg, ink, text_alpha))
                d.line(
                    (PAD * S, (TITLE_Y + 28) * S, (W - PAD) * S, (TITLE_Y + 28) * S),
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

                    d.rounded_rectangle(
                        (X0 * S, y + 1 * S, (X0 + BAR_W) * S, y + (BAR_H + 1) * S),
                        radius=4 * S,
                        fill=track,
                    )
                    frac = lerp(r_prev[r_i], r_cur[r_i], ep)
                    if frac > 0.005:
                        bw = max(5 * S, int(round(frac * BAR_W * S)))
                        d.rounded_rectangle(
                            (X0 * S, y + 1 * S, X0 * S + bw, y + (BAR_H + 1) * S),
                            radius=4 * S,
                            fill=kind_col(kind),
                        )

                    vx = (X0 + BAR_W + 14) * S
                    if val is not None:
                        val_s = f"{val:5.1f} {unit}"
                        vc = blend_rgb(bg, kind_col(kind) if kind in ("primary", "warn") else ink, text_alpha)
                        d.text((vx, y), val_s, font=f_val, fill=vc)
                        d.text(
                            (vx + 100 * S, y + 2 * S),
                            note,
                            font=f_note,
                            fill=blend_rgb(bg, dim, text_alpha),
                        )
                    else:
                        d.text((vx, y + 2 * S), note, font=f_note, fill=blend_rgb(bg, dim, text_alpha))

                rgb_frames.append(im)
                if raw_p == 1.0:
                    hold_frames.append(im)
                durations.append(dur)

        # Build ONE exact global 256-color palette (exact solid colors + smooth AA ramps)
        forced = [canvas, bg, border, ink, dim, track]
        for k in ("primary", "secondary", "baseline", "muted", "warn"):
            c = kind_col(k)
            forced.append(c)
            for step in range(1, 7):
                forced.append(blend_rgb(bg, c, step / 7.0))
        for step in range(1, 10):
            forced.append(blend_rgb(bg, ink, step / 10.0))
            forced.append(blend_rgb(bg, dim, step / 10.0))

        pal = build_global_palette(hold_frames, forced)
        q_frames = [quantize_crisp(f, pal) for f in rgb_frames]
        q_frames[0].save(
            OUT / f"speedup-{mode}.gif",
            save_all=True,
            append_images=q_frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )


# =============================================================================
# 2. 2x Retina Architecture Pipeline PNGs (`docs/pipeline-{dark,light}.png`)
# =============================================================================
def build_pipeline_pngs() -> None:
    # Saved at full 2x Retina resolution (1840x1040) for razor-sharp display at width="880"
    S = 2
    W, H = 920, 520
    themes = {
        "dark": dict(
            canvas="#0d1117", card="#151b23", border="#30363d", ink="#f0f6fc", dim="#8b949e",
            kw="#ff7b72", fn="#d2a8ff", strc="#a5d6ff", num="#79c0ff", ok="#3fb950",
            arrow="#8b949e", accent="#00e5ff",
            pills={
                "disk": ("#30363d", "#c9d1d9"),
                "metal": ("#1f3a5f", "#58a6ff"),
                "slru": ("#133a2c", "#3fb950"),
                "spec": ("#3a1f5f", "#d2a8ff"),
            },
        ),
        "light": dict(
            canvas="#ffffff", card="#f6f8fa", border="#d0d7de", ink="#1f2328", dim="#57606a",
            kw="#cf222e", fn="#8250df", strc="#0a3069", num="#0550ae", ok="#1a7f37",
            arrow="#57606a", accent="#0969da",
            pills={
                "disk": ("#eaeef2", "#24292f"),
                "metal": ("#ddf4ff", "#0969da"),
                "slru": ("#dafbe1", "#1a7f37"),
                "spec": ("#fbefff", "#8250df"),
            },
        ),
    }

    f_hdr = sans(15 * S, "Semibold")
    f_pill = mono(11 * S, "Semibold")
    f_code = mono(12.5 * S, "Regular")
    f_sub = sans(12 * S, "Regular")
    f_arr = sans(12 * S, "Medium")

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
            d.line(((x + 14) * S, (y + 39) * S, (x + cw - 14) * S, (y + 39) * S), fill=hex_rgb(th["border"]), width=1 * S)
            d.text(((x + 18) * S, (y + 11) * S), title, font=f_hdr, fill=hex_rgb(th["ink"]))
            pbg, pfg = th["pills"][pill_key]
            pw = max(64, len(pill_txt) * 8 + 20)
            px = x + cw - pw - 14
            d.rounded_rectangle((px * S, (y + 9) * S, (px + pw) * S, (y + 31) * S), radius=10 * S, fill=hex_rgb(pbg))
            tb = d.textbbox((0, 0), pill_txt, font=f_pill)
            tw = tb[2] - tb[0]
            d.text((px * S + (pw * S - tw) // 2, (y + 13) * S), pill_txt, font=f_pill, fill=hex_rgb(pfg))

            cy = y + 52
            for segs in code_lines:
                cx = (x + 18) * S
                for txt, col_key in segs:
                    d.text((cx, cy * S), txt, font=f_code, fill=hex_rgb(th[col_key]))
                    bb = d.textbbox((0, 0), txt, font=f_code)
                    cx += bb[2] - bb[0]
                cy += 21

            d.text(((x + 18) * S, (y + ch - 27) * S), footer, font=f_sub, fill=hex_rgb(th["dim"]))

        def arrow_h(x1: int, y: int, x2: int, top_lbl: str = "", bot_lbl: str = ""):
            c = hex_rgb(th["arrow"])
            d.line((x1 * S, y * S, x2 * S, y * S), fill=c, width=2 * S)
            d.polygon([(x2 * S, y * S), ((x2 - 8) * S, (y - 5) * S), ((x2 - 8) * S, (y + 5) * S)], fill=c)
            mx = (x1 + x2) // 2
            if top_lbl:
                tb = d.textbbox((0, 0), top_lbl, font=f_arr)
                d.text((mx * S - (tb[2] - tb[0]) // 2, (y - 21) * S), top_lbl, font=f_arr, fill=hex_rgb(th["accent"]))
            if bot_lbl:
                tb = d.textbbox((0, 0), bot_lbl, font=f_arr)
                d.text((mx * S - (tb[2] - tb[0]) // 2, (y + 7) * S), bot_lbl, font=f_arr, fill=c)

        def arrow_v(x: int, y1: int, y2: int, lbl1: str, lbl2: str = ""):
            c = hex_rgb(th["arrow"])
            d.line((x * S, y1 * S, x * S, y2 * S), fill=c, width=2 * S)
            d.polygon([(x * S, y2 * S), ((x - 5) * S, (y2 - 8) * S), ((x + 5) * S, (y2 - 8) * S)], fill=c)
            my = (y1 + y2) // 2
            d.text(((x + 12) * S, (my - 15) * S), lbl1, font=f_arr, fill=c)
            if lbl2:
                d.text(((x + 12) * S, (my + 2) * S), lbl2, font=f_arr, fill=hex_rgb(th["dim"]))

        draw_card(
            20, 20, 395, 202, "SafeTensors Checkpoint", "disk", "disk",
            [
                [("let ", "kw"), ("ckpt = ", "ink"), ("Checkpoint::open", "fn"), ("(dir)?;", "ink")],
                [("ckpt.", "ink"), ("set_target_quant", "fn"), ("(", "ink"), ("MXFP4", "num"), (");", "ink")],
                [("ckpt.", "ink"), ("set_expert_cache", "fn"), ("(", "ink"), ("19_456 MiB", "num"), (");", "ink")],
                [("// zero eager routed-expert load", "dim")],
                [("// shared weights: 4.3G -> 2.27G", "dim")],
            ],
            "46.55 GiB on disk · read-only mmap · zero Python",
        )
        draw_card(
            505, 20, 395, 202, "Route-Only Prefill & Overlap", "Metal 4.1", "metal",
            [
                [("phase 1: ", "kw"), ("route_topk", "fn"), ("(x) -> ", "ink"), ("10 / 512", "num"), (" ids", "ink")],
                [("async:   ", "kw"), ("prefetch_selected", "fn"), ("(missing_ids);", "ink")],
                [("phase 2: ", "kw"), ("gpu_attn_and_shared_ffn", "fn"), ("();", "ink")],
                [("// storage I/O hides behind GPU", "dim")],
                [("// 0.8 ms route · 55% stays cold", "dim")],
            ],
            "Only routed experts ever leave SSD",
        )
        draw_card(
            20, 290, 395, 206, "Bounded SLRU Expert Pool", "19 GiB cap", "slru",
            [
                [("shared_mxfp4 : ", "ink"), (" 2.27 GiB", "num"), (" (fixed)", "dim")],
                [("slru_slabs   : ", "ink"), ("19.00 GiB", "ok"), (" (hard bound)", "dim")],
                [("kv_fp16+gdp  : ", "ink"), (" 1.92 GiB", "num"), (" (rolling snaps)", "dim")],
                [("total_peak   : ", "kw"), ("23.19 GiB", "ok"), (" · 0 B swap", "ok")],
                [("// fits 32-36 GiB M5 Pro cleanly", "dim")],
            ],
            "Hot experts stay GPU-pinned · cold scans evicted safely",
        )
        draw_card(
            505, 290, 395, 206, "Metal 4.1 NAX + Verified Spec", "DFlash2 / MTP", "spec",
            [
                [("prefill: ", "kw"), ("quant_nax_hyb_128x64", "fn"), ("()", "ink")],
                [("decode:  ", "kw"), ("quant_simt_q512", "fn"), ("(4-row SIMD)", "ink")],
                [("draft:   ", "kw"), ("propose_dflash2_or_mtp", "fn"), ("()", "ink")],
                [("verify:  ", "kw"), ("target_verify_rollback", "fn"), ("()", "ink")],
                [("// 91-160 tok/s 95B · 275 tok/s 35B", "ok")],
            ],
            "Target model stays 100% authoritative · bit-exact greedy",
        )

        arrow_h(417, 121, 502, "top_k routes", "mmap slices")
        arrow_v(217, 224, 287, "selected planes", "SLRU admission")
        arrow_v(702, 224, 287, "resident slab ptrs", "zero-copy bind")
        arrow_h(417, 393, 502, "GPU addresses", "1-CB dispatch")

        im.save(OUT / f"pipeline-{mode}.png", optimize=True)


# =============================================================================
# 3. 2x Retina Stacked Memory Breakdown (`docs/memory-{dark,light}.png`)
# =============================================================================
def build_memory_pngs() -> None:
    S = 2
    W, H = 880, 390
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

    f_title = mono(14 * S, "Semibold")
    f_lbl = mono(12.5 * S, "Semibold")
    f_lbl_r = mono(12.5 * S, "Regular")
    f_val = mono(12.5 * S, "Bold")
    f_note = mono(11 * S, "Regular")
    f_cap = mono(10.5 * S, "Semibold")

    for mode, th in themes.items():
        im = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((1 * S, 1 * S, (W - 2) * S, (H - 2) * S), radius=11 * S, fill=hex_rgb(th["bg"]) + (255,), outline=hex_rgb(th["border"]) + (255,), width=1 * S)
        d.text((24 * S, 20 * S), "Mistral 5 95B-A7B · peak physical memory vs 36 GiB M5 Pro ceiling", font=f_title, fill=hex_rgb(th["ink"]))

        lx = 24
        for col_k, name in [("shared", "MXFP4 shared (2.3G)"), ("exp_pro", "SLRU expert pool"), ("kv", "FP16 KV + GDP + arena"), ("mlx", "MLX full load")]:
            d.rounded_rectangle((lx * S, 48 * S, (lx + 11) * S, 59 * S), radius=3 * S, fill=hex_rgb(th[col_k]))
            d.text(((lx + 16) * S, 46 * S), name, font=f_note, fill=hex_rgb(th["dim"]))
            lx += len(name) * 7 + 34

        x0, bar_w, max_g = 212, 404, 50.0
        y_start = 106
        row_h = 41

        for tick in [0, 10, 20, 30, 40, 50]:
            gx = int(round((x0 + (tick / max_g) * bar_w) * S))
            d.line((gx, 90 * S, gx, (y_start + len(rows) * row_h) * S), fill=hex_rgb(th["grid"]), width=1 * S)
            lbl = f"{tick}G"
            tb = d.textbbox((0, 0), lbl, font=f_note)
            d.text((gx - (tb[2] - tb[0]) // 2, (y_start + len(rows) * row_h + 6) * S), lbl, font=f_note, fill=hex_rgb(th["dim"]))

        gx_cap = int(round((x0 + (27.0 / max_g) * bar_w) * S))
        for yy in range(98 * S, (y_start + len(rows) * row_h) * S, 10 * S):
            d.line((gx_cap, yy, gx_cap, min(yy + 5 * S, (y_start + len(rows) * row_h) * S)), fill=hex_rgb(th["cap"]), width=2 * S)
        cap_txt = "36G M5 Pro GPU cap (~27G)"
        tb = d.textbbox((0, 0), cap_txt, font=f_cap)
        cw = (tb[2] - tb[0]) + 18 * S
        d.rounded_rectangle((gx_cap - cw // 2, 72 * S, gx_cap + cw // 2, 93 * S), radius=5 * S, fill=hex_rgb(th["cap_bg"]), outline=hex_rgb(th["cap"]), width=1 * S)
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

        im.save(OUT / f"memory-{mode}.png", optimize=True)


# =============================================================================
# 4. 2x Retina Zero-Dither Live Terminal HUD GIF (`docs/hud-dark.gif`)
# =============================================================================
def build_hud_gif() -> None:
    # True 2x Retina output (1704x792) displayed at width="820" — crisp SF Mono + vector bars!
    S = 2
    W, H = 852, 396
    f_hdr = mono(12 * S, "Bold")
    f_txt = mono(10.5 * S, "Regular")
    f_txt_b = mono(10.5 * S, "Semibold")
    f_sm = mono(9.8 * S, "Regular")
    f_sm_b = mono(9.8 * S, "Semibold")

    canvas = hex_rgb("#0d1117")
    bg = hex_rgb("#070b14")
    panel = hex_rgb("#0c1322")
    chrome = hex_rgb("#11192c")
    border = hex_rgb("#1e3554")
    border_hi = hex_rgb("#00b8d9")
    cyan = hex_rgb("#00f0ff")
    cyan_fill = blend_rgb(panel, cyan, 0.14)
    mag = hex_rgb("#ff2a85")
    green = hex_rgb("#00e896")
    green_fill = blend_rgb(panel, green, 0.14)
    violet = hex_rgb("#a855f7")
    amber = hex_rgb("#ffb800")
    white = hex_rgb("#f0f6fc")
    dim = hex_rgb("#7d8ea8")
    grid = hex_rgb("#18253a")
    empty_seg = hex_rgb("#19263c")

    base_tps = [88, 96, 114, 134, 146, 154, 159, 161, 156, 163, 159, 165, 158, 161, 164, 160, 162, 157, 161, 165, 161, 158, 160, 163]

    def draw_seg_bar(d: ImageDraw.ImageDraw, x: int, y: int, n_total: int, n_fill: int, col: tuple[int, int, int]):
        sw, sh, gap = 7 * S, 8 * S, 2 * S
        for k in range(n_total):
            sx = x * S + k * (sw + gap)
            d.rounded_rectangle((sx, y * S, sx + sw, y * S + sh), radius=2 * S, fill=col if k < n_fill else empty_seg)

    def draw_right(d: ImageDraw.ImageDraw, right_x: int, y: int, txt: str, font: ImageFont.FreeTypeFont, col: tuple[int, int, int]):
        tb = d.textbbox((0, 0), txt, font=font)
        d.text((right_x * S - (tb[2] - tb[0]), y * S), txt, font=font, fill=col)

    def draw_pill(d: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, radius: int, fill: tuple[int, int, int], txt: str, font: ImageFont.FreeTypeFont, fg: tuple[int, int, int]):
        d.rounded_rectangle((x1 * S, y1 * S, x2 * S, y2 * S), radius=radius * S, fill=fill)
        tb = d.textbbox((0, 0), txt, font=font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        tx = x1 * S + ((x2 - x1) * S - tw) // 2 - tb[0]
        ty = y1 * S + ((y2 - y1) * S - th) // 2 - tb[1]
        d.text((tx, ty), txt, font=font, fill=fg)

    rgb_frames: list[Image.Image] = []
    N = 18
    for f_idx in range(N):
        im = Image.new("RGB", (W * S, H * S), canvas)
        d = ImageDraw.Draw(im)

        # Window frame + macOS title bar
        d.rounded_rectangle((1 * S, 1 * S, (W - 2) * S, (H - 2) * S), radius=10 * S, fill=bg, outline=border, width=1 * S)
        d.rounded_rectangle((2 * S, 2 * S, (W - 3) * S, 28 * S), radius=9 * S, fill=chrome)
        d.rectangle((2 * S, 18 * S, (W - 3) * S, 28 * S), fill=chrome)
        for idx_dot, dc in enumerate([hex_rgb("#ff5f56"), hex_rgb("#ffbd2e"), hex_rgb("#27c93f")]):
            cx = (18 + idx_dot * 16) * S
            d.ellipse((cx - 4.5 * S, 10 * S, cx + 4.5 * S, 19 * S), fill=dc)
        d.text((88 * S, 8 * S), "inferrax serve Mistral-Large-5-95B-A7B --quant mxfp4 --expert-cache-mib 19456 --cc 4", font=f_sm, fill=dim)

        # Top command header
        d.rounded_rectangle((14 * S, 38 * S, (W - 14) * S, 92 * S), radius=7 * S, fill=panel, outline=border_hi, width=1 * S)
        d.text((26 * S, 47 * S), "INFERRAX", font=f_hdr, fill=cyan)
        d.text((98 * S, 47 * S), "v0.1.0", font=f_hdr, fill=mag)
        draw_pill(d, 154, 46, 226, 63, 4, cyan, "METAL 4.1", f_sm_b, bg)

        # Pulsing live beacon circle
        dot_col = green if (f_idx % 2 == 0) else cyan
        d.ellipse((446 * S, 50 * S, 455 * S, 59 * S), fill=dot_col)
        d.text((462 * S, 47 * S), "LIVE", font=f_hdr, fill=dot_col)
        d.text((504 * S, 47 * S), "http://127.0.0.1:8085", font=f_hdr, fill=white)

        cur_tps = base_tps[(f_idx + 12) % len(base_tps)] + (f_idx % 3) * 0.3
        draw_pill(d, 672, 45, 762, 64, 4, mag, f"{cur_tps:5.1f} tok/s", f_sm_b, white)
        draw_right(d, W - 26, 48, f"00:14:{20 + f_idx:02d}", f_sm, cyan)
        d.text(
            (26 * S, 72 * S),
            "MODEL Mistral-Large-5-95B-A7B   QUANT mxfp4/auto   CTX 131,072   SPEC mtp(d=3)   KV fp16   SLOTS 1/4",
            font=f_sm,
            fill=dim,
        )

        # Left waveform: Throughput
        d.rounded_rectangle((14 * S, 100 * S, 420 * S, 212 * S), radius=7 * S, fill=panel, outline=border, width=1 * S)
        d.text((26 * S, 108 * S), "THROUGHPUT WAVEFORM", font=f_txt_b, fill=cyan)
        draw_right(d, 408, 109, f"{cur_tps:5.1f}  avg 151.4  pk 166", f_sm_b, mag)
        gx0, gy0, gw, gh = 58, 128, 350, 62
        for frac, ylbl in [(0.0, "180"), (0.5, " 90"), (1.0, "  0")]:
            gy = int((gy0 + frac * gh) * S)
            d.line((gx0 * S, gy, (gx0 + gw) * S, gy), fill=grid, width=1 * S)
            d.text((26 * S, gy - 5 * S), ylbl, font=f_sm, fill=dim)

        pts = []
        n_pts = 18
        for i in range(n_pts):
            v = base_tps[(f_idx + i) % len(base_tps)] + math.sin((f_idx + i) * 0.65) * 4.0
            px = int((gx0 + (i / (n_pts - 1)) * gw) * S)
            py = int((gy0 + (1.0 - min(1.0, v / 180.0)) * gh) * S)
            pts.append((px, py))
        area = [(pts[0][0], int((gy0 + gh) * S))] + pts + [(pts[-1][0], int((gy0 + gh) * S))]
        d.polygon(area, fill=cyan_fill)
        for i in range(len(pts) - 1):
            lc = cyan if i < len(pts) - 4 else mag
            d.line((pts[i], pts[i + 1]), fill=lc, width=2 * S)
        lx, ly = pts[-1]
        d.ellipse((lx - 3.5 * S, ly - 3.5 * S, lx + 3.5 * S, ly + 3.5 * S), fill=mag)
        toks_out = 14820 + f_idx * 18
        d.text((26 * S, 195 * S), f"TOKENS OUT {toks_out:,}      REQUESTS 18", font=f_sm, fill=dim)

        # Right waveform: Unified Memory & TTFT
        d.rounded_rectangle((432 * S, 100 * S, (W - 14) * S, 212 * S), radius=7 * S, fill=panel, outline=border, width=1 * S)
        d.text((444 * S, 108 * S), "UNIFIED MEMORY & TTFT", font=f_txt_b, fill=green)
        draw_right(d, W - 26, 109, "23.1G  pk 23.2G", f_sm_b, green)
        mx0 = 476
        for frac, ylbl in [(0.0, "26G"), (0.5, "13G"), (1.0, " 0G")]:
            gy = int((gy0 + frac * gh) * S)
            d.line((mx0 * S, gy, (mx0 + gw) * S, gy), fill=grid, width=1 * S)
            d.text((444 * S, gy - 5 * S), ylbl, font=f_sm, fill=dim)
        mpts = []
        mem_vals = [12, 16.5, 19.4, 21.3, 22.5, 22.9, 23.0, 23.1, 23.1, 23.1, 23.1, 23.2, 23.1, 23.1, 23.2, 23.1]
        for i, mv in enumerate(mem_vals):
            px = int((mx0 + (i / (len(mem_vals) - 1)) * gw) * S)
            py = int((gy0 + (1.0 - mv / 26.0) * gh) * S)
            mpts.append((px, py))
        marea = [(mpts[0][0], int((gy0 + gh) * S))] + mpts + [(mpts[-1][0], int((gy0 + gh) * S))]
        d.polygon(marea, fill=green_fill)
        for i in range(len(mpts) - 1):
            d.line((mpts[i], mpts[i + 1]), fill=green, width=2 * S)
        d.text((444 * S, 195 * S), "TTFT 166ms", font=f_sm_b, fill=violet)
        # Mini TTFT vector bar sparkline
        for bi, bh in enumerate([10, 6, 4, 3, 4, 3, 3, 5, 3, 3, 3]):
            bx = (526 + bi * 7) * S
            by_bot = 205 * S
            d.rectangle((bx, by_bot - bh * S, bx + 4 * S, by_bot), fill=mag if bi == 0 else cyan)
        d.text((626 * S, 195 * S), "0 B swap", font=f_sm_b, fill=green)

        # Subsystem Telemetry Gauges (crisp vector segments)
        d.rounded_rectangle((14 * S, 220 * S, (W - 14) * S, 280 * S), radius=7 * S, fill=panel, outline=border, width=1 * S)
        d.text((26 * S, 227 * S), "SUBSYSTEM TELEMETRY", font=f_sm_b, fill=violet)
        draw_right(d, W - 26, 227, "APPLE SILICON // UNIFIED RAM", f_sm, dim)

        d.text((26 * S, 244 * S), "EXPERTS", font=f_sm_b, fill=amber)
        draw_seg_bar(d, 80, 246, 12, 11, amber)
        d.text((196 * S, 244 * S), "19.0/19.0 GiB", font=f_sm_b, fill=white)
        d.text((288 * S, 244 * S), "hit 96%", font=f_sm, fill=dim)

        d.text((444 * S, 244 * S), "PREFIX ", font=f_sm_b, fill=green)
        draw_seg_bar(d, 498, 246, 12, 10, green)
        d.text((614 * S, 244 * S), "3/4 slots", font=f_sm_b, fill=green)
        d.text((682 * S, 244 * S), "184k tok saved", font=f_sm, fill=dim)

        d.text((26 * S, 262 * S), "SPEC   ", font=f_sm_b, fill=violet)
        draw_seg_bar(d, 80, 264, 12, 8, violet)
        d.text((196 * S, 262 * S), "66.4% acc", font=f_sm_b, fill=cyan)
        d.text((268 * S, 262 * S), "2,140/3,223 (rep 0)", font=f_sm, fill=dim)

        d.text((444 * S, 262 * S), "UNIFIED", font=f_sm_b, fill=cyan)
        draw_seg_bar(d, 498, 264, 12, 5, green)
        d.text((614 * S, 262 * S), "23.2/64.0 GiB", font=f_sm_b, fill=white)
        d.text((710 * S, 262 * S), "shared 2.3G", font=f_sm, fill=dim)

        # Live Neural Stream
        d.rounded_rectangle((14 * S, 288 * S, (W - 14) * S, 372 * S), radius=7 * S, fill=panel, outline=border, width=1 * S)
        d.text((26 * S, 295 * S), "LIVE NEURAL STREAM", font=f_sm_b, fill=mag)
        draw_right(d, W - 26, 295, "1 active · 18 total", f_sm, dim)
        live_out = 210 + f_idx * 14
        draw_pill(d, 26, 313, 76, 327, 3, mag, "STREAM", f_sm_b, white)
        d.text(
            (86 * S, 314 * S),
            f"POST /v1/chat/completions  37,627 in (37,292 cache) -> {live_out:>3} out  {cur_tps:5.1f} t/s  [cache][think]",
            font=f_sm_b,
            fill=cyan,
        )
        d.text(
            (26 * S, 333 * S),
            "23:58:14  200  POST /v1/chat/completions  37,292 in (36,800 cache) -> 322 out  160.1 t/s  ttft 166ms  [cache][tool]",
            font=f_sm,
            fill=white,
        )
        d.text(
            (26 * S, 351 * S),
            "23:57:40  200  POST /v1/messages          22,760 in (22,748 cache) -> 418 out  152.7 t/s  ttft 118ms  [cache][think]",
            font=f_sm,
            fill=dim,
        )

        d.text(
            (20 * S, 378 * S),
            "OAI http://127.0.0.1:8085/v1   |   ANTHROPIC http://127.0.0.1:8085   |   Ctrl-C: detach & debrief",
            font=f_sm,
            fill=dim,
        )

        rgb_frames.append(im)

    forced = [canvas, bg, panel, chrome, border, border_hi, cyan, cyan_fill, mag, green, green_fill, violet, amber, white, dim, grid, empty_seg]
    for c in (cyan, mag, green, violet, amber, white, dim):
        for st in range(1, 6):
            forced.append(blend_rgb(panel, c, st / 6.0))
    pal = build_global_palette([rgb_frames[0], rgb_frames[N // 2], rgb_frames[-1]], forced)
    q_frames = [quantize_crisp(f, pal) for f in rgb_frames]
    q_frames[0].save(
        OUT / "hud-dark.gif",
        save_all=True,
        append_images=q_frames[1:],
        duration=140,
        loop=0,
        optimize=True,
    )


# =============================================================================
# 5. 2x Retina Zero-Dither Animated KLD / Quantization Quality GIF (`docs/kld-{dark,light}.gif`)
# =============================================================================
KLD_SLIDES = [
    (
        "Mistral 5 95B-A7B · Full-Vocab KL Divergence vs Native (lower is better)",
        "KLD",
        0.22,
        [
            ("bf16",     0.00170, "0.00170", "secondary", "98.4% top-1 · PPL 8.05"),
            ("int8-row", 0.00259, "0.00259", "secondary", "98.0% top-1 · PPL 8.03"),
            ("mxfp8",    0.00718, "0.00718", "secondary", "95.5% top-1 · PPL 7.95"),
            ("nvfp4",    0.07640, "0.07640", "primary",   "83.3% top-1 · native lm_head"),
            ("mxfp4",    0.07791, "0.07791", "primary",   "86.5% top-1 · native lm_head"),
            ("int4-row", 0.21265, "0.21265", "warn",      "76.7% top-1 · fastest 175 t/s"),
        ],
    ),
    (
        "Mistral 5 95B-A7B · Top-5 & Top-1 Token Agreement vs Native (245 steps)",
        "%",
        100.0,
        [
            ("bf16",     100.0, "100.0%", "secondary", "98.4% top-1 · 7.92 GiB shr"),
            ("int8-row", 100.0, "100.0%", "secondary", "98.0% top-1 · 4.08 GiB shr"),
            ("mxfp8",    100.0, "100.0%", "secondary", "95.5% top-1 · 4.19 GiB shr"),
            ("mxfp4",    100.0, "100.0%", "primary",   "86.5% top-1 · 2.67 GiB shr"),
            ("nvfp4",     99.2, " 99.2%", "primary",   "83.3% top-1 · 2.76 GiB shr"),
            ("int4-row",  97.1, " 97.1%", "warn",      "76.7% top-1 · 2.57 GiB shr"),
        ],
    ),
    (
        "Mistral 5 95B-A7B · Shared Weight Footprint (--quant, lower is better)",
        "GiB",
        8.2,
        [
            ("int4-row", 2.57, "2.57 GiB", "primary",   "-40% vs native · 175.0 tok/s"),
            ("mxfp4",    2.67, "2.67 GiB", "primary",   "-38% vs native · 160.1 tok/s"),
            ("nvfp4",    2.76, "2.76 GiB", "primary",   "-36% vs native · 171.1 tok/s"),
            ("int8-row", 4.08, "4.08 GiB", "secondary", " -5% vs native · 0.0026 KLD"),
            ("mxfp8",    4.19, "4.19 GiB", "secondary", " -3% vs native · 0.0072 KLD"),
            ("bf16",     7.92, "7.92 GiB", "baseline",  "1.8× native    · 103.7 tok/s"),
        ],
    ),
]


def build_kld_gifs() -> None:
    S = 2
    W, H = 840, 294
    PAD = 26
    X0 = 132
    BAR_W = 286
    BAR_H = 18
    TITLE_Y = 24
    ROW_Y = 74
    LINE = 33

    f_title = mono(13.5 * S, "Semibold")
    f_lbl = mono(12.5 * S, "Regular")
    f_lbl_b = mono(12.5 * S, "Semibold")
    f_val = mono(12.5 * S, "Bold")
    f_note = mono(11.2 * S, "Regular")
    f_foot = mono(10.2 * S, "Regular")

    TRANS_FRAMES = 14
    TRANS_MS = 32
    HOLD_MS = 3000

    for mode, th in SPEEDUP_THEMES.items():
        canvas = hex_rgb(th["canvas"])
        bg = hex_rgb(th["bg"])
        border = hex_rgb(th["border"])
        ink = hex_rgb(th["ink"])
        dim = hex_rgb(th["dim"])
        track = hex_rgb(th["track"])

        def kind_col(k: str) -> tuple[int, int, int]:
            return hex_rgb(th[k])

        def slide_ratios(idx: int) -> list[float]:
            _, _, mx, rows = KLD_SLIDES[idx]
            return [max(0.015, min(1.0, r[1] / mx)) for r in rows]

        rgb_frames: list[Image.Image] = []
        hold_frames: list[Image.Image] = []
        durations: list[int] = []
        n_slides = len(KLD_SLIDES)

        for s_idx in range(n_slides):
            prev_idx = (s_idx - 1) % n_slides
            r_prev = slide_ratios(prev_idx)
            r_cur = slide_ratios(s_idx)
            title, _unit, _mx, rows = KLD_SLIDES[s_idx]

            steps = [(k / TRANS_FRAMES, TRANS_MS) for k in range(1, TRANS_FRAMES)] + [(1.0, HOLD_MS)]
            for raw_p, dur in steps:
                ep = ease_in_out(raw_p)
                text_alpha = ease_in_out(max(0.0, (raw_p - 0.25) / 0.75)) if raw_p < 1.0 else 1.0

                im = Image.new("RGB", (W * S, H * S), canvas)
                d = ImageDraw.Draw(im)
                d.rounded_rectangle(
                    (1 * S, 1 * S, (W - 2) * S, (H - 2) * S),
                    radius=11 * S,
                    fill=bg,
                    outline=border,
                    width=1 * S,
                )

                for di in range(n_slides):
                    dx = (W - PAD - (n_slides - 1 - di) * 14) * S
                    dy = (TITLE_Y + 8) * S
                    dc = kind_col("primary") if di == s_idx else border
                    rr = 3.5 * S if di == s_idx else 2.5 * S
                    d.ellipse((dx - rr, dy - rr, dx + rr, dy + rr), fill=dc)

                d.text((PAD * S, TITLE_Y * S), title, font=f_title, fill=blend_rgb(bg, ink, text_alpha))
                d.line(
                    (PAD * S, (TITLE_Y + 28) * S, (W - PAD) * S, (TITLE_Y + 28) * S),
                    fill=border,
                    width=1 * S,
                )

                for r_i, (label, _val, val_s, kind, note) in enumerate(rows):
                    y = (ROW_Y + r_i * LINE) * S
                    is_hi = kind in ("primary", "secondary")
                    lbl_col = blend_rgb(bg, ink if is_hi else dim, text_alpha)
                    d.text(
                        (PAD * S, y),
                        label,
                        font=f_lbl_b if kind == "primary" else f_lbl,
                        fill=lbl_col,
                    )

                    d.rounded_rectangle(
                        (X0 * S, y + 1 * S, (X0 + BAR_W) * S, y + (BAR_H + 1) * S),
                        radius=4 * S,
                        fill=track,
                    )
                    frac = lerp(r_prev[r_i], r_cur[r_i], ep)
                    bw = max(6 * S, int(round(frac * BAR_W * S)))
                    d.rounded_rectangle(
                        (X0 * S, y + 1 * S, X0 * S + bw, y + (BAR_H + 1) * S),
                        radius=4 * S,
                        fill=kind_col(kind),
                    )

                    vx = (X0 + BAR_W + 16) * S
                    vc = blend_rgb(
                        bg,
                        kind_col(kind) if kind in ("primary", "secondary", "warn") else ink,
                        text_alpha,
                    )
                    d.text((vx, y), f"{val_s:>8}", font=f_val, fill=vc)
                    d.text(
                        (vx + 90 * S, y + 2 * S),
                        note,
                        font=f_note,
                        fill=blend_rgb(bg, dim, text_alpha),
                    )

                d.text(
                    (PAD * S, (H - 22) * S),
                    "examples/quant_kld.rs · 245 full-vocab steps · native default: 4.31 GiB, 0.00000 KLD, PPL 8.031",
                    font=f_foot,
                    fill=dim,
                )

                rgb_frames.append(im)
                if raw_p == 1.0:
                    hold_frames.append(im)
                durations.append(dur)

        forced = [canvas, bg, border, ink, dim, track]
        for k in ("primary", "secondary", "baseline", "muted", "warn"):
            c = kind_col(k)
            forced.append(c)
            for step in range(1, 7):
                forced.append(blend_rgb(bg, c, step / 7.0))
        for step in range(1, 10):
            forced.append(blend_rgb(bg, ink, step / 10.0))
            forced.append(blend_rgb(bg, dim, step / 10.0))

        pal = build_global_palette(hold_frames, forced)
        q_frames = [quantize_crisp(f, pal) for f in rgb_frames]
        q_frames[0].save(
            OUT / f"kld-{mode}.gif",
            save_all=True,
            append_images=q_frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )


if __name__ == "__main__":
    build_speedup_gifs()
    build_pipeline_pngs()
    build_memory_pngs()
    build_hud_gif()
    build_kld_gifs()
    for p in sorted(OUT.glob("*")):
        if p.suffix in (".png", ".gif"):
            print(f"{p.name:24s} {p.stat().st_size / 1024:6.1f} KB")

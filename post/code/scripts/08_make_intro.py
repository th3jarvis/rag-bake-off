"""Creative ~18s motion-graphics intro for the post.

Pure procedural: animated gradients, drifting particles, racing bars,
glitchy text strobes. No slideshow vibes. Output: post/rag_bakeoff_intro.mp4 + .gif
"""
import math
import random
from pathlib import Path

import numpy as np
from moviepy import VideoClip
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "post"

W, H = 1280, 720
FPS = 30
DURATION = 18.0
FONT = "/System/Library/Fonts/Helvetica.ttc"

# Brand palette
BLUE = (91, 141, 239)
ORANGE = (224, 122, 95)
DARK = (15, 18, 36)
LIGHT = (240, 244, 252)
ACCENT = (255, 200, 80)


# ─── easing ─────────────────────────────────────────────────────────────────

def ease_out_cubic(t: float) -> float:
    return 1 - (1 - t) ** 3


def ease_in_out(t: float) -> float:
    return 0.5 * (1 - math.cos(math.pi * max(0, min(1, t))))


def clamp01(t: float) -> float:
    return max(0.0, min(1.0, t))


def lerp(a, b, t):
    if isinstance(a, tuple):
        return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))
    return a + (b - a) * t


# ─── particles ──────────────────────────────────────────────────────────────

random.seed(42)
PARTICLES = [
    {
        "x": random.uniform(0, W),
        "y": random.uniform(0, H),
        "r": random.uniform(2, 6),
        "speed": random.uniform(8, 35),
        "angle": random.uniform(0, 2 * math.pi),
        "color": random.choice([BLUE, ORANGE, ACCENT, (200, 220, 255)]),
        "phase": random.uniform(0, 2 * math.pi),
    }
    for _ in range(120)
]


def draw_particles(img: Image.Image, t: float, alpha: float = 0.55):
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for p in PARTICLES:
        x = (p["x"] + math.cos(p["angle"]) * p["speed"] * t) % W
        y = (p["y"] + math.sin(p["angle"]) * p["speed"] * t) % H
        glow = 0.5 + 0.5 * math.sin(t * 2 + p["phase"])
        r = p["r"] * (0.7 + 0.6 * glow)
        c = (*p["color"], int(255 * alpha * (0.3 + 0.7 * glow)))
        draw.ellipse([x - r, y - r, x + r, y + r], fill=c)
    overlay = overlay.filter(ImageFilter.GaussianBlur(1.5))
    img.alpha_composite(overlay)


# ─── gradient bg ────────────────────────────────────────────────────────────

def gradient_bg(t: float) -> Image.Image:
    """Diagonal radial-ish gradient that shifts hue over time."""
    # Sample 4 corner colors that drift
    phase = t * 0.4
    c00 = lerp(DARK, (30, 30, 70), 0.5 + 0.5 * math.sin(phase))
    c01 = lerp(DARK, (60, 30, 90), 0.5 + 0.5 * math.cos(phase * 1.3))
    c10 = lerp(DARK, (20, 50, 90), 0.5 + 0.5 * math.sin(phase * 0.7 + 1))
    c11 = lerp(DARK, (40, 60, 100), 0.5 + 0.5 * math.cos(phase * 0.9 + 2))

    # Bilinear interpolation across the canvas using numpy
    yy = np.linspace(0, 1, H)[:, None]
    xx = np.linspace(0, 1, W)[None, :]
    arr = np.zeros((H, W, 3), dtype=np.float32)
    for i, (c0, c1) in enumerate([(c00, c01), (c10, c11)]):
        # top-row colour at this x
        pass
    # Simpler: do per-channel
    for ch in range(3):
        top = c00[ch] * (1 - xx) + c01[ch] * xx
        bot = c10[ch] * (1 - xx) + c11[ch] * xx
        arr[:, :, ch] = top * (1 - yy) + bot * yy

    img = Image.fromarray(arr.astype(np.uint8), "RGB").convert("RGBA")
    return img


# ─── text helpers ───────────────────────────────────────────────────────────

def draw_text(img: Image.Image, text: str, pos, size, color, weight="bold",
              alpha: float = 1.0, glow: bool = False, anchor="mm",
              kerning: int = 0):
    font = ImageFont.truetype(FONT, size)
    if glow:
        glow_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow_layer)
        gd.text(pos, text, font=font, fill=(*color, int(120 * alpha)), anchor=anchor)
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(8))
        img.alpha_composite(glow_layer)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.text(pos, text, font=font, fill=(*color, int(255 * alpha)), anchor=anchor)
    img.alpha_composite(layer)


def kinetic_letters(img: Image.Image, text: str, t_local: float, t_total: float,
                    pos_y: int, size: int, color, scatter: float = 80):
    """Each letter slides in from random offset + fades."""
    font = ImageFont.truetype(FONT, size)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    bbox = d.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    start_x = (W - text_w) // 2
    x = start_x
    for i, ch in enumerate(text):
        # Stagger per-letter timing
        per_letter_delay = 0.08
        t_letter = clamp01((t_local - i * per_letter_delay) / max(0.001, t_total - i * per_letter_delay))
        ease = ease_out_cubic(t_letter)
        offset_y = (1 - ease) * scatter * (1 if i % 2 == 0 else -1)
        alpha = ease
        ch_bbox = d.textbbox((0, 0), ch, font=font)
        ch_w = ch_bbox[2] - ch_bbox[0]
        d.text((x + ch_w / 2, pos_y + offset_y), ch, font=font,
               fill=(*color, int(255 * alpha)), anchor="mm")
        x += ch_w
    img.alpha_composite(layer)


def glitch_overlay(img: Image.Image, t: float, intensity: float = 0.3):
    """RGB channel offset glitch effect, sporadically."""
    if random.random() > intensity:
        return
    arr = np.array(img)
    shift = random.randint(2, 8)
    arr[:, :, 0] = np.roll(arr[:, :, 0], shift, axis=1)
    arr[:, :, 2] = np.roll(arr[:, :, 2], -shift, axis=1)
    img.paste(Image.fromarray(arr), (0, 0))


# ─── scenes ──────────────────────────────────────────────────────────────────

def scene_intro(t: float, t0: float, dur: float, img: Image.Image):
    """0-4.5s: title reveal with kinetic letters + particles."""
    t_local = t - t0
    if t_local < 0 or t_local > dur:
        return
    draw_particles(img, t, alpha=0.45)
    if t_local < 2.5:
        kinetic_letters(img, "RAG bake-off", t_local, 1.6, H // 2 - 30, 130, LIGHT)
    else:
        # Hold + subtitle
        draw_text(img, "RAG bake-off", (W // 2, H // 2 - 30), 130, LIGHT, glow=True)
        sub_t = clamp01((t_local - 2.5) / 1.0)
        sub_alpha = ease_out_cubic(sub_t)
        draw_text(img, "PageIndex  vs  standard chunk + embed", (W // 2, H // 2 + 80),
                  42, ACCENT, alpha=sub_alpha, weight="reg")


def scene_dataflow(t: float, t0: float, dur: float, img: Image.Image):
    """4.5-8.5s: animated dots streaming across, suggesting data flow."""
    t_local = t - t0
    if t_local < 0 or t_local > dur:
        return
    draw_particles(img, t, alpha=0.55)
    # Streaming horizontal lines
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for i in range(12):
        y = 100 + i * 50
        speed = 250 + (i * 17) % 100
        x_start = (-200 + (t * speed + i * 137) % (W + 400))
        length = 80 + (i * 23) % 100
        color = BLUE if i % 2 == 0 else ORANGE
        d.line([x_start, y, x_start + length, y], fill=(*color, 180), width=3)
    overlay = overlay.filter(ImageFilter.GaussianBlur(0.8))
    img.alpha_composite(overlay)
    # Caption fades in/out
    caption_t = clamp01(t_local / 1.0)
    out_t = clamp01((t_local - 3.0) / 1.0)
    alpha = ease_in_out(caption_t) * (1 - ease_in_out(out_t))
    draw_text(img, "10 pipelines.  4 real 10-Ks.", (W // 2, H // 2 - 20),
              60, LIGHT, alpha=alpha)
    draw_text(img, "Same answer model.  Different retriever.", (W // 2, H // 2 + 60),
              36, (200, 210, 230), alpha=alpha, weight="reg")


def scene_race(t: float, t0: float, dur: float, img: Image.Image):
    """8.5-13.5s: two bars race upward — 98% vs 85%."""
    t_local = t - t0
    if t_local < 0 or t_local > dur:
        return
    draw_particles(img, t, alpha=0.3)
    # Bars
    bar_w = 180
    base_y = H - 100
    max_h = 460
    target_pi = 0.94
    target_bl = 0.93
    rise = ease_out_cubic(clamp01(t_local / 2.5))
    pi_h = max_h * target_pi * rise
    bl_h = max_h * target_bl * rise

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    # PageIndex bar (left)
    pi_x = W // 2 - bar_w - 60
    d.rectangle([pi_x, base_y - pi_h, pi_x + bar_w, base_y],
                fill=(*BLUE, 230))
    d.rectangle([pi_x, base_y - pi_h, pi_x + bar_w, base_y - pi_h + 8],
                fill=(*LIGHT, 220))
    # Baseline bar (right)
    bl_x = W // 2 + 60
    d.rectangle([bl_x, base_y - bl_h, bl_x + bar_w, base_y],
                fill=(*ORANGE, 230))
    d.rectangle([bl_x, base_y - bl_h, bl_x + bar_w, base_y - bl_h + 8],
                fill=(*LIGHT, 220))
    # Baseline
    d.line([0, base_y, W, base_y], fill=(*LIGHT, 100), width=2)
    img.alpha_composite(overlay)

    # Numbers count up
    pi_num = int(target_pi * 100 * rise)
    bl_num = int(target_bl * 100 * rise)
    draw_text(img, f"{pi_num}%", (pi_x + bar_w // 2, base_y - pi_h - 50),
              78, BLUE, glow=True)
    draw_text(img, f"{bl_num}%", (bl_x + bar_w // 2, base_y - bl_h - 50),
              78, ORANGE, glow=True)
    # Labels
    draw_text(img, "PageIndex 5.4", (pi_x + bar_w // 2, base_y + 40),
              26, LIGHT, weight="reg")
    draw_text(img, "$11.05", (pi_x + bar_w // 2, base_y + 75),
              22, (200, 210, 230), weight="reg", alpha=rise)
    draw_text(img, "Tuned · 5.4-mini + emb-large", (bl_x + bar_w // 2, base_y + 40),
              26, LIGHT, weight="reg")
    draw_text(img, "$0.16   ·   ~70× cheaper", (bl_x + bar_w // 2, base_y + 75),
              22, ACCENT, weight="reg", alpha=rise)
    draw_text(img, "answer accuracy", (W // 2, 80),
              42, ACCENT, weight="reg")


def scene_strobes(t: float, t0: float, dur: float, img: Image.Image):
    """13.5-16s: rapid strobing data points."""
    t_local = t - t0
    if t_local < 0 or t_local > dur:
        return
    draw_particles(img, t, alpha=0.4)
    facts = [
        ("94 %",    "PageIndex 5.4  ·  51 / 54 across four 10-Ks"),
        ("93 %",    "Tuned baseline  ·  50 / 54  ·  1/70th the cost"),
        ("$318 B",  "fictional T-Bills the naive baseline invented"),
        ("AMD",     "where the cheap baseline got 3/7. PageIndex 5.4 got 7/7"),
    ]
    # Cycle through facts every 0.6s
    i = int(t_local / 0.55) % len(facts)
    fact_t = (t_local % 0.55) / 0.55
    alpha = ease_in_out(min(1.0, fact_t * 2)) * (1 - max(0.0, (fact_t - 0.7) / 0.3))
    big, small = facts[i]
    color = BLUE if i % 2 == 0 else ORANGE
    draw_text(img, big, (W // 2, H // 2 - 40), 200, color, glow=True, alpha=alpha)
    draw_text(img, small, (W // 2, H // 2 + 100), 38, LIGHT,
              weight="reg", alpha=alpha)
    glitch_overlay(img, t, intensity=0.2)


def scene_outro(t: float, t0: float, dur: float, img: Image.Image):
    """16-18s: final CTA."""
    t_local = t - t0
    if t_local < 0 or t_local > dur:
        return
    draw_particles(img, t, alpha=0.6)
    pulse = 0.85 + 0.15 * math.sin(t * 6)
    fade_in = ease_out_cubic(clamp01(t_local / 0.6))
    draw_text(img, "Read on.", (W // 2, H // 2 - 30),
              int(140 * pulse), LIGHT, glow=True, alpha=fade_in)
    draw_text(img, "↓", (W // 2, H // 2 + 100),
              60, ACCENT, alpha=fade_in)


SCENES = [
    (scene_intro,    0.0, 4.5),
    (scene_dataflow, 4.5, 4.0),
    (scene_race,     8.5, 5.0),
    (scene_strobes, 13.5, 2.5),
    (scene_outro,   16.0, 2.0),
]


def make_frame(t: float):
    img = gradient_bg(t)
    for fn, t0, dur in SCENES:
        if t0 <= t < t0 + dur:
            fn(t, t0, dur, img)
    # Drop alpha
    return np.array(img.convert("RGB"))


def main():
    print(f"rendering {DURATION}s motion-graphics intro at {FPS}fps -> "
          f"{int(DURATION * FPS)} frames")
    clip = VideoClip(make_frame, duration=DURATION)
    mp4 = OUT / "rag_bakeoff_intro.mp4"
    print(f"writing {mp4} ...")
    clip.write_videofile(str(mp4), fps=FPS, codec="libx264", audio=False,
                         preset="medium", bitrate="3000k", logger=None)

    gif = OUT / "rag_bakeoff_intro.gif"
    print(f"writing {gif} ...")
    clip.resized(0.5).write_gif(str(gif), fps=12, logger=None)

    print(f"done: {mp4.name} ({mp4.stat().st_size/1024/1024:.1f} MB)  +  "
          f"{gif.name} ({gif.stat().st_size/1024/1024:.1f} MB)")


if __name__ == "__main__":
    main()

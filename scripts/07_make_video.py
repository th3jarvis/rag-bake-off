"""Build a short slideshow video (MP4 + GIF) summarizing the bake-off.

Uses moviepy 2.x. Renders text via PIL to avoid an ImageMagick dependency.
"""
import sys
from pathlib import Path

import numpy as np
from moviepy import ColorClip, CompositeVideoClip, ImageClip, concatenate_videoclips
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "post" / "images"
OUT = ROOT / "post"

W, H = 1280, 720
FPS = 24
BG = (245, 247, 250)  # near-white grey

# macOS system fonts
FONT_BOLD = "/System/Library/Fonts/Helvetica.ttc"
FONT_REG = "/System/Library/Fonts/Helvetica.ttc"


def text_image(lines, font_size=56, color=(30, 40, 60), bold=True,
               align="center", max_width=W - 120, line_gap=18) -> Image.Image:
    """Render multi-line text on a transparent image sized to fit."""
    font = ImageFont.truetype(FONT_BOLD if bold else FONT_REG, font_size)
    # measure
    dummy = Image.new("RGBA", (max_width, 2000), (0, 0, 0, 0))
    d = ImageDraw.Draw(dummy)
    line_heights = []
    line_widths = []
    for ln in lines:
        bbox = d.textbbox((0, 0), ln, font=font)
        line_widths.append(bbox[2] - bbox[0])
        line_heights.append(bbox[3] - bbox[1])
    total_h = sum(line_heights) + line_gap * (len(lines) - 1)
    total_w = max(line_widths)
    img = Image.new("RGBA", (total_w + 8, total_h + 12), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    y = 0
    for ln, lh, lw in zip(lines, line_heights, line_widths):
        x = (img.width - lw) // 2 if align == "center" else 0
        d.text((x, y), ln, font=font, fill=color)
        y += lh + line_gap
    return img


def slide(elements, duration: float):
    """Compose a slide: a colored background + (image/text) elements with positions."""
    bg = ColorClip(size=(W, H), color=BG, duration=duration)
    layers = [bg]
    for el in elements:
        clip = el["clip"].with_duration(duration)
        if "pos" in el:
            clip = clip.with_position(el["pos"])
        layers.append(clip)
    return CompositeVideoClip(layers, size=(W, H)).with_duration(duration)


def img_clip_from_pil(pil_img: Image.Image) -> ImageClip:
    return ImageClip(np.array(pil_img))


def fit_image(path: Path, max_w: int, max_h: int) -> ImageClip:
    """Load and resize an image to fit within (max_w, max_h)."""
    pil = Image.open(path).convert("RGB")
    iw, ih = pil.size
    scale = min(max_w / iw, max_h / ih)
    new_w, new_h = int(iw * scale), int(ih * scale)
    resized = pil.resize((new_w, new_h), Image.LANCZOS)
    return img_clip_from_pil(resized)


def make_slides():
    slides = []

    # 1. Title
    slides.append(slide([
        {"clip": img_clip_from_pil(text_image(
            ["RAG bake-off"], font_size=96, color=(20, 30, 60))),
         "pos": ("center", 220)},
        {"clip": img_clip_from_pil(text_image(
            ["PageIndex  vs  standard chunk+embed RAG"],
            font_size=44, color=(80, 90, 110), bold=False)),
         "pos": ("center", 360)},
        {"clip": img_clip_from_pil(text_image(
            ["40 questions  ·  2 real 10-Ks  ·  honest scoring"],
            font_size=32, color=(120, 130, 150), bold=False)),
         "pos": ("center", 470)},
    ], duration=4.5))

    # 2. The setup
    slides.append(slide([
        {"clip": img_clip_from_pil(text_image(["The setup"], font_size=72,
                                              color=(20, 30, 60))),
         "pos": ("center", 60)},
        {"clip": img_clip_from_pil(text_image([
            "Apple FY2024 10-K  (121 pages)",
            "Berkshire 2024 Annual Report  (150 pages)",
            "",
            "8/10/7 questions per bucket  (Apple)",
            "5/6/4 questions per bucket  (Berkshire)",
        ], font_size=38, color=(50, 60, 80), bold=False, line_gap=16)),
         "pos": ("center", 230)},
    ], duration=5.0))

    # 3. PageIndex architecture
    slides.append(slide([
        {"clip": img_clip_from_pil(text_image(
            ["PageIndex pipeline"], font_size=52, color=(214, 182, 86))),
         "pos": ("center", 30)},
        {"clip": fit_image(IMG / "01_pageindex_pipeline.png", W - 80, H - 200),
         "pos": ("center", 130)},
        {"clip": img_clip_from_pil(text_image(
            ["LLM navigates a TOC tree  ·  no embeddings"],
            font_size=30, color=(80, 90, 110), bold=False)),
         "pos": ("center", H - 70)},
    ], duration=5.5))

    # 4. Baseline architecture
    slides.append(slide([
        {"clip": img_clip_from_pil(text_image(
            ["Baseline RAG pipeline"], font_size=52, color=(184, 84, 80))),
         "pos": ("center", 30)},
        {"clip": fit_image(IMG / "02_baseline_pipeline.png", W - 80, H - 200),
         "pos": ("center", 130)},
        {"clip": img_clip_from_pil(text_image(
            ["chunks + embeddings + FAISS  top-5  cosine"],
            font_size=30, color=(80, 90, 110), bold=False)),
         "pos": ("center", H - 70)},
    ], duration=5.5))

    # 5. Headline result
    slides.append(slide([
        {"clip": img_clip_from_pil(text_image(["The headline"],
                                              font_size=56, color=(20, 30, 60))),
         "pos": ("center", 60)},
        {"clip": img_clip_from_pil(text_image(["98%"], font_size=180,
                                              color=(91, 141, 239))),
         "pos": (200, 200)},
        {"clip": img_clip_from_pil(text_image(["PageIndex"],
                                              font_size=40, color=(91, 141, 239),
                                              bold=False)),
         "pos": (240, 420)},
        {"clip": img_clip_from_pil(text_image(["correct"],
                                              font_size=28, color=(120, 130, 150),
                                              bold=False)),
         "pos": (270, 480)},
        {"clip": img_clip_from_pil(text_image(["85%"], font_size=180,
                                              color=(224, 122, 95))),
         "pos": (820, 200)},
        {"clip": img_clip_from_pil(text_image(["Baseline RAG"],
                                              font_size=40, color=(224, 122, 95),
                                              bold=False)),
         "pos": (810, 420)},
        {"clip": img_clip_from_pil(text_image(["correct"],
                                              font_size=28, color=(120, 130, 150),
                                              bold=False)),
         "pos": (885, 480)},
        {"clip": img_clip_from_pil(text_image(
            ["across 40 questions on Apple + Berkshire 2024 filings"],
            font_size=28, color=(120, 130, 150), bold=False)),
         "pos": ("center", H - 80)},
    ], duration=5.5))

    # 6. Accuracy by bucket
    slides.append(slide([
        {"clip": img_clip_from_pil(text_image(
            ["Where the gap lives"], font_size=56, color=(20, 30, 60))),
         "pos": ("center", 30)},
        {"clip": fit_image(IMG / "chart_accuracy_by_bucket.png", W - 80, H - 220),
         "pos": ("center", 120)},
        {"clip": img_clip_from_pil(text_image(
            ["Numeric tables broke top-K cosine"],
            font_size=30, color=(80, 90, 110), bold=False)),
         "pos": ("center", H - 70)},
    ], duration=5.5))

    # 7. Cost
    slides.append(slide([
        {"clip": img_clip_from_pil(text_image(
            ["The cost"], font_size=56, color=(20, 30, 60))),
         "pos": ("center", 30)},
        {"clip": fit_image(IMG / "chart_cost.png", W - 80, H - 240),
         "pos": ("center", 120)},
        {"clip": img_clip_from_pil(text_image(
            ["PageIndex queries are ~9× more expensive  ·  median 6s vs 1.5s"],
            font_size=28, color=(80, 90, 110), bold=False)),
         "pos": ("center", H - 70)},
    ], duration=5.0))

    # 8. Outro
    slides.append(slide([
        {"clip": img_clip_from_pil(text_image(
            ["Use PageIndex when…"], font_size=56, color=(20, 30, 60))),
         "pos": ("center", 80)},
        {"clip": img_clip_from_pil(text_image([
            "long structured documents  (10-K, contracts, policies)",
            "hallucinated specifics would be expensive",
            "you can pay 7s latency and ~10× per-query cost",
        ], font_size=34, color=(50, 60, 80), bold=False, line_gap=18)),
         "pos": ("center", 240)},
        {"clip": img_clip_from_pil(text_image(
            ["Full writeup, code, and charts in the post"],
            font_size=30, color=(120, 130, 150), bold=False)),
         "pos": ("center", H - 90)},
    ], duration=4.5))

    return slides


def main():
    print("composing slides...")
    slides = make_slides()
    video = concatenate_videoclips(slides, method="compose")
    print(f"total duration: {video.duration:.1f}s")

    mp4 = OUT / "rag_bakeoff.mp4"
    print(f"writing {mp4} ...")
    video.write_videofile(str(mp4), fps=FPS, codec="libx264", audio=False,
                          preset="medium", bitrate="2500k", logger=None)

    gif = OUT / "rag_bakeoff.gif"
    print(f"writing {gif} ...")
    # Downscale for GIF to keep file size manageable for Medium
    small = video.resized(0.55)
    small.write_gif(str(gif), fps=10, logger=None)

    sz_mp4 = mp4.stat().st_size / 1024 / 1024
    sz_gif = gif.stat().st_size / 1024 / 1024
    print(f"\ndone: {mp4.name} ({sz_mp4:.1f} MB)  +  {gif.name} ({sz_gif:.1f} MB)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate the vision benchmark fixtures (requires Pillow)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures"
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def shapes() -> None:
    image = Image.new("RGB", (480, 240), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((60, 60, 180, 180), fill=(220, 30, 30))
    draw.rectangle((300, 70, 430, 170), fill=(30, 60, 220))
    image.save(OUT / "shapes.png")


def text503() -> None:
    image = Image.new("RGB", (640, 220), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 10, 630, 210), outline=(200, 30, 30), width=4)
    draw.text((40, 60), "ERROR 503", fill=(180, 20, 20), font=font(64))
    image.save(OUT / "text503.png")


def ui() -> None:
    image = Image.new("RGB", (640, 360), (245, 245, 245))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 640, 60), fill=(40, 90, 160))
    draw.text((20, 16), "Settings", fill="white", font=font(26))
    draw.rectangle((30, 100, 610, 170), fill=(255, 225, 225), outline=(200, 40, 40), width=2)
    draw.text((50, 122), "Connection failed: retry", fill=(150, 20, 20), font=font(24))
    draw.rectangle((30, 210, 160, 260), fill=(70, 140, 220))
    draw.text((62, 222), "Retry", fill="white", font=font(22))
    image.save(OUT / "ui.png")


def table() -> None:
    image = Image.new("RGB", (560, 260), "white")
    draw = ImageDraw.Draw(image)
    rows = [("Region", "Q1", "Q2"), ("East", "31", "42"), ("West", "17", "29")]
    for row_index, row in enumerate(rows):
        for column_index, text in enumerate(row):
            x = 30 + column_index * 170
            y = 30 + row_index * 70
            draw.rectangle((x, y, x + 160, y + 60), outline="black", width=2)
            draw.text((x + 12, y + 14), text, fill="black", font=font(24))
    image.save(OUT / "table.png")


def spatial() -> None:
    image = Image.new("RGB", (520, 240), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((60, 70, 190, 170), fill=(30, 60, 220))
    draw.ellipse((320, 60, 460, 180), fill=(30, 170, 80))
    image.save(OUT / "spatial.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for builder in (shapes, text503, ui, table, spatial):
        builder()
    print(f"fixtures written to {OUT}")


if __name__ == "__main__":
    main()

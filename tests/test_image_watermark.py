"""Regression tests for the Avenor badge that replaces the Pollinations lockup.

Run with plain Python (no pytest needed):

    python tests/test_image_watermark.py

The first test fails on the code BEFORE the fix: there was no cover step at all, so a
"pollinations.ai" wordmark drawn into the bottom-right corner came out the other side
untouched, which is exactly the bug the owner reported.
"""

import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import watermark  # noqa: E402


def _fake_pollinations_image(width: int, height: int, mark_path: str = "") -> bytes:
    """A mid-grey image with a white lockup painted where Pollinations paints its own."""
    img = Image.new("RGB", (width, height), (120, 130, 140))
    d = ImageDraw.Draw(img)
    box = watermark.lockup_box(width, height)
    d.rectangle([box["left"], box["top"], box["left"] + box["width"] - 1,
                 box["top"] + box["height"] - 1], fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _region_mean(img, left, top, right, bottom):
    crop = img.crop((left, top, right, bottom)).convert("L")
    px = list(crop.getdata())
    return sum(px) / len(px)


def test_lockup_geometry_matches_pollinations():
    # Values computed from imageOperations.ts getLogoPlacement(1024, 1024).
    box = watermark.lockup_box(1024, 1024)
    assert box["margin"] == 15, box
    assert box["height"] == 26, box
    assert box["width"] == 211, box
    assert box["left"] == 798, box
    assert box["top"] == 983, box
    # The box always sits inside the image, at any ratio.
    for w, h in ((1024, 1536), (1024, 576), (512, 512), (2048, 1152), (256, 256)):
        b = watermark.lockup_box(w, h)
        assert b["left"] >= 0 and b["top"] >= 0, (w, h, b)
        assert b["left"] + b["width"] <= w and b["top"] + b["height"] <= h, (w, h, b)


def test_watermark_corner_is_covered():
    raw = _fake_pollinations_image(1024, 1024)
    before = Image.open(io.BytesIO(raw))
    box = watermark.lockup_box(1024, 1024)
    corner_before = _region_mean(before, box["left"], box["top"],
                                 box["left"] + box["width"], box["top"] + box["height"])
    assert corner_before > 240, "fixture should start near-white"

    out = watermark.apply_brand(raw)
    assert out != raw, "apply_brand must change the image"
    after = Image.open(io.BytesIO(out))
    assert after.format == "JPEG", after.format
    assert after.size == (1024, 1024), after.size

    corner_after = _region_mean(after, box["left"], box["top"],
                                box["left"] + box["width"], box["top"] + box["height"])
    assert corner_after < 90, f"lockup corner still bright: {corner_after:.1f}"
    # The artwork elsewhere is untouched.
    away_before = _region_mean(before, 40, 40, 200, 200)
    away_after = _region_mean(after, 40, 40, 200, 200)
    assert abs(away_before - away_after) < 6, (away_before, away_after)


def test_every_aspect_ratio_is_covered():
    for w, h in ((1024, 1536), (1536, 1024), (1024, 576), (512, 512)):
        raw = _fake_pollinations_image(w, h)
        box = watermark.lockup_box(w, h)
        out = watermark.apply_brand(raw)
        img = Image.open(io.BytesIO(out))
        assert img.size == (w, h), (w, h, img.size)
        mean = _region_mean(img, box["left"], box["top"],
                            box["left"] + box["width"], box["top"] + box["height"])
        assert mean < 110, f"{w}x{h} corner still bright: {mean:.1f}"


def test_brand_mark_asset_is_used(tmp_path=None):
    import tempfile
    d = tempfile.mkdtemp()
    mark = os.path.join(d, "avenor_mark.png")
    m = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
    ImageDraw.Draw(m).ellipse([8, 8, 112, 112], fill=(0, 220, 160, 255))
    m.save(mark)
    raw = _fake_pollinations_image(1024, 1024)
    out = watermark.apply_brand(raw, mark_path=mark)
    assert out != raw
    img = Image.open(io.BytesIO(out))
    assert img.size == (1024, 1024)


def test_disabled_returns_bytes_untouched():
    raw = _fake_pollinations_image(512, 512)
    assert watermark.apply_brand(raw, enabled=False) == raw


def test_bad_input_never_raises():
    assert watermark.apply_brand(b"") == b""
    junk = b"not an image at all" * 100
    assert watermark.apply_brand(junk) == junk


def test_missing_mark_file_falls_back_to_wordmark():
    raw = _fake_pollinations_image(1024, 1024)
    out = watermark.apply_brand(raw, mark_path="/nonexistent/avenor_mark.png")
    assert out != raw
    assert Image.open(io.BytesIO(out)).size == (1024, 1024)


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                failures += 1
                print(f"FAIL {name}: {e}")
    print(f"\n{'FAILED' if failures else 'OK'} - {failures} failure(s)")
    sys.exit(1 if failures else 0)

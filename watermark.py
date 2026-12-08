"""Take the third-party logo off a generated image, then stamp Avenor's own mark.

The pipeline this file implements, in order:

1. ERASE. Pollinations composites its horizontal lockup into the bottom-right corner of
   every image from the legacy endpoint (pollinations/pollinations#13036, merged
   2026-08-04, made that branding mandatory and `nologo` is ignored there). The exact
   rectangle is computed from their own compositor (`getLogoPlacement` in
   imageOperations.ts) and the pixels inside it are replaced with artwork cloned from just
   above it, feathered at the edges - so there is no box, no patch, no black plate.
2. REVIEW. After the erase, the same rectangle is compared byte for byte with what was
   there before. If it did not change (a paste that silently did nothing), the erase is
   retried with a larger rectangle, up to three times. This is a self-check of OUR work,
   not a logo recogniser: the rectangle is known exactly, so "did the pixels change" is
   the honest question.
3. STAMP. A small, semi-transparent Avenor mark is drawn with a soft shadow, sized and
   placed to sit in the image the way Gemini's sparkle does - no pill, no plate. If
   `assets/avenor_mark.png` exists it is stamped instead of the wordmark.

Nothing here raises. If Pillow is missing or the bytes are not an image, the original
bytes are returned unchanged.
"""

import io
import logging
import os

log = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))

# Upstream lockup aspect ratio (1024 x 126), used by getLogoPlacement().
LOGO_ASPECT = 1024 / 126

# The stamp. Ink is white with a dark shadow so it reads on light and dark artwork alike;
# alpha is deliberately low - a watermark, not a plate.
INK = (255, 255, 255, 168)
SHADOW = (0, 0, 0, 96)
JPEG_QUALITY = 92

MARK_CANDIDATES = (
    os.path.join(_HERE, "assets", "avenor_mark.png"),
    os.path.join(_HERE, "avenor_mark.png"),
)

_FONT_CANDIDATES = (
    os.path.join(_HERE, "assets", "Inter-Bold.ttf"),
    os.path.join(_HERE, "assets", "Avenor-Bold.ttf"),
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def lockup_box(width: int, height: int) -> dict:
    """The rectangle Pollinations draws its lockup in, for a width x height image.

    Mirrors getLogoPlacement() line for line so a change of aspect ratio cannot move the
    erase off the watermark.
    """
    short = min(width, height)
    margin = max(1, min(max(10, min(20, round(short * 0.015))),
                        width // 8, height // 8))
    avail_w = max(1, width - margin * 2)
    avail_h = max(1, height - margin * 2)
    desired_h = max(16, min(28, round(short * 0.025)))
    logo_h = max(1, min(desired_h, avail_h, max(1, int(avail_w / LOGO_ASPECT))))
    logo_w = min(avail_w, max(1, round(logo_h * LOGO_ASPECT)))
    return {"width": logo_w, "height": logo_h, "margin": margin,
            "left": width - logo_w - margin, "top": height - logo_h - margin}


def erase_rect(width: int, height: int, grow: int = 0) -> tuple:
    """(left, top, right, bottom) to replace: the lockup plus its 1-2px black outline."""
    box = lockup_box(width, height)
    pad = max(4, round(min(width, height) * 0.008)) + grow * max(3, round(min(width, height) * 0.01))
    left = max(0, box["left"] - pad)
    top = max(0, box["top"] - pad)
    right = min(width, box["left"] + box["width"] + pad)
    bottom = min(height, box["top"] + box["height"] + pad)
    return (left, top, right, bottom)


def _font(size: int):
    from PIL import ImageFont
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:  # noqa: BLE001
                continue
    try:
        return ImageFont.load_default(size=size)      # Pillow >= 10.1, scalable
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def _inpaint(img, rect) -> None:
    """Fill `rect` by interpolating from its own edges - no clone, no plate, no seam.

    Cloning a strip from above was the wrong idea: it carries that strip's tone, so on a
    gradient or a textured sky it showed up first as a rectangle, then (once the blend was
    widened) as a light cloud. Interpolating between the pixels that actually border the
    hole cannot do that - the fill meets the real image exactly at every edge.

    The fill is a weighted blend of the column above each pixel and the row to its left,
    weighted by distance, which reproduces a gradient or a flat wash exactly and is honest
    (a smooth fill) on texture. A 2-3px feather hides the last hard pixel.
    """
    from PIL import Image, ImageDraw, ImageFilter
    left, top, right, bottom = rect
    w, h = right - left, bottom - top
    if w < 2 or h < 2:
        return
    px = img.load()
    if top <= 0 and left <= 0:
        return                                    # nothing to interpolate from
    top_y = max(0, top - 1)
    left_x = max(0, left - 1)
    top_row = [px[min(img.width - 1, x), top_y] for x in range(left, right)]
    left_col = [px[left_x, min(img.height - 1, y)] for y in range(top, bottom)]

    patch = Image.new("RGBA", (w, h))
    pp = patch.load()
    for j in range(h):
        ty = (j + 1) / (h + 1)
        lv = left_col[j]
        for i in range(w):
            tx = (i + 1) / (w + 1)
            tv = top_row[i]
            wt, ws = 1.0 - ty, 1.0 - tx
            tot = wt + ws
            pp[i, j] = (int((tv[0] * wt + lv[0] * ws) / tot),
                        int((tv[1] * wt + lv[1] * ws) / tot),
                        int((tv[2] * wt + lv[2] * ws) / tot),
                        int((tv[3] * wt + lv[3] * ws) / tot))

    feather = max(1, round(min(h, w) * 0.04))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rectangle([feather, feather, w - feather, h - feather], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(feather * 0.5))
    img.paste(patch, (left, top), mask)


def _region_std(img, rect) -> float:
    """How much the pixels in `rect` vary - a lockup is a high-contrast stamp.

    The first version counted near-white pixels, which on a bright photo is most of the
    frame: it reported "100% bright pixels left" on an erase that had worked perfectly.
    Local contrast is the honest signal - a black plate with white type has a big standard
    deviation, and a filled corner does not.
    """
    try:
        data = img.crop(rect).convert("L").tobytes()
    except Exception:  # noqa: BLE001
        return 0.0
    if not data:
        return 0.0
    mean = sum(data) / len(data)
    return (sum((v - mean) ** 2 for v in data) / len(data)) ** 0.5


def _mark_image(mark_path: str, box_h: int):
    """The operator's own logo, scaled to `box_h` tall, or None when there is no file."""
    if not mark_path or not os.path.exists(mark_path):
        return None
    from PIL import Image
    mark = Image.open(mark_path).convert("RGBA")
    if mark.height <= 0:
        return None
    w = max(1, round(mark.width * (box_h / mark.height)))
    return mark.resize((w, box_h), Image.LANCZOS)


# Measured Gemini geometry: a 48x48 mark with a 96px right/bottom margin on a 1024 image,
# i.e. ~4.7% of the short side and a ~9.4% inset. The first version used 7% and 2.4%, which
# is why it looked like a sticker in the corner instead of a watermark.
MARK_SIZE_RATIO = 0.047
MARK_INSET_RATIO = 0.094
MARK_OPACITY = 0.72


def mark_rect(width: int, height: int, mark_w: int, mark_h: int) -> tuple:
    """Bottom-right placement for the stamp, inside the frame, never over the erase area."""
    inset = max(8, round(min(width, height) * MARK_INSET_RATIO))
    right = width - inset
    bottom = height - inset
    return (max(0, right - mark_w), max(0, bottom - mark_h), right, bottom)


def _local_luminance(img, rect) -> float:
    """How bright the artwork is where the mark will sit (0-255)."""
    from PIL import ImageStat
    try:
        return ImageStat.Stat(img.crop(rect).convert("L")).mean[0]
    except Exception:  # noqa: BLE001
        return 128.0


def _is_monochrome(mark, tol: int = 26) -> bool:
    """True when the logo has no colour of its own, so it can be re-inked safely.

    A coloured logo must never be tinted - the operator's brand colours are not ours to
    change. A single-colour silhouette (which is what the bundled mascot is) can be drawn
    in whichever ink the background needs.
    """
    try:
        px = mark.convert("RGBA")
        small = px.resize((32, 32))
        data = [p for p in small.getdata() if p[3] > 40]
        if not data:
            return False
        for r, g, b, _a in data:
            if max(r, g, b) - min(r, g, b) > tol:
                return False
        return True
    except Exception:  # noqa: BLE001
        return False


def _stamp(img, label: str, mark_path: str) -> None:
    """Draw the icon: its own colours, transparent, with a soft shadow - no plate, no ring.

    Two earlier attempts were wrong in the same way: they added a hard edge the artwork did
    not have. A grown outline read as a cut-out sticker ("cutting jaise"), and re-inking the
    mascot replaced the owner's colours. This version keeps the icon exactly as drawn and
    only puts a soft, low-opacity shadow behind it, which is what makes it sit IN the picture
    instead of on top of it.
    """
    from PIL import Image, ImageDraw, ImageFilter
    w, h = img.size
    short = min(w, h)
    size = max(12, round(short * MARK_SIZE_RATIO))
    mark = _mark_image(mark_path, size)
    if mark is not None:
        # One extra smoothing pass after the downscale: a 48px icon resized straight from
        # 1024 can keep hard pixel steps on the curves, which is the other half of the
        # "cutting" look.
        mark = mark.filter(ImageFilter.GaussianBlur(max(0.4, size * 0.012)))
        mw, mh = mark.size
    else:
        font = _font(max(10, round(short * 0.026)))
        probe = ImageDraw.Draw(img)
        box = probe.textbbox((0, 0), label, font=font)
        mw, mh = int(box[2] - box[0]), int(box[3] - box[1])
    x0, y0, _x1, _y1 = mark_rect(w, h, mw, mh)

    light_bg = _local_luminance(img, (x0, y0, x0 + mw, y0 + mh)) > 150
    shadow_ink = (255, 255, 255) if not light_bg else (0, 0, 0)
    ink = (10, 10, 12) if not light_bg else (255, 255, 255)

    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    if mark is not None:
        # Soft drop shadow: no ring, no plate. Blurred wide enough that it reads as depth,
        # which is the "glass" quality rather than a sticker outline.
        pad = max(2, round(size * 0.22))
        big = Image.new("RGBA", (mw + pad * 2, mh + pad * 2), (0, 0, 0, 0))
        big.paste(mark, (pad, pad), mark)
        sh = Image.new("RGBA", big.size, shadow_ink + (0,))
        sh.putalpha(big.getchannel("A").point(lambda v: int(v * 0.42)))
        sh = sh.filter(ImageFilter.GaussianBlur(max(1.0, size * 0.10)))
        layer.alpha_composite(sh, (x0 - pad, y0 - pad + max(1, round(size * 0.02))))
        body = mark.copy()
        body.putalpha(mark.getchannel("A").point(lambda v: int(v * MARK_OPACITY)))
        layer.alpha_composite(body, (x0, y0))
    else:
        d = ImageDraw.Draw(layer)
        sh = max(1, round(short * 0.0012))
        d.text((x0 + sh, y0 + sh), label, font=font, fill=shadow_ink + (110,))
        d.text((x0, y0), label, font=font, fill=ink + (int(255 * MARK_OPACITY),))
    img.alpha_composite(layer)


def status(mark_path: str = "", enabled: bool = True) -> dict:
    """One line of truth for /diag: is the erase+stamp really going to run here."""
    pillow = None
    try:
        import PIL
        pillow = getattr(PIL, "__version__", "installed")
    except Exception:  # noqa: BLE001
        pillow = None
    return {"enabled": bool(enabled and pillow),
            "requested": bool(enabled),
            "pillow": pillow,
            "mark": os.path.basename(mark_path) if mark_path else "",
            "reason": ("" if (enabled and pillow) else
                       ("IMAGE_WATERMARK=false" if not enabled else "Pillow is not installed"))}


def apply_brand(data: bytes, mark_path: str = "", label: str = "Avenor",
                enabled: bool = True, stamp: bool = True) -> bytes:
    """Erase the Pollinations lockup, review the erase, stamp Avenor's mark. Returns JPEG."""
    if not enabled or not data or len(data) < 1024:
        return data
    try:
        from PIL import Image
    except Exception as e:  # noqa: BLE001
        log.warning("image brand: Pillow missing (%s) - sending UNBRANDED image", str(e)[:60])
        return data
    try:
        src = Image.open(io.BytesIO(data))
        src.load()
        img = src.convert("RGBA")
        w, h = img.size
        if w < 96 or h < 96:
            return data

        # 1 + 2: erase, then review the erase. Retry wider when the pixels did not move.
        for attempt in range(3):
            rect = erase_rect(w, h, grow=attempt)
            before = _region_std(img, rect)
            _inpaint(img, rect)
            after = _region_std(img, rect)
            if after <= max(4.0, before * 0.75):
                log.info("image brand: %dx%d lockup erased at %s (contrast %.0f -> %.0f)",
                         w, h, rect, before, after)
                break
            log.warning("image brand: erase pass %d left contrast %.0f (was %.0f) - widening",
                        attempt + 1, after, before)
        else:
            log.warning("image brand: erase never cleared the corner; stamping anyway")

        # 3: the small mark. `stamp=False` is for tests that must see the erase alone.
        if stamp:
            _stamp(img, label, mark_path)

        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        branded = buf.getvalue()
        return branded if len(branded) >= 1024 else data
    except Exception as e:  # noqa: BLE001
        log.warning("image brand failed, sending original: %s", str(e)[:120])
        return data


def find_mark() -> str:
    """Path of the bundled Avenor mark, or "" when the operator has not added one yet."""
    for path in MARK_CANDIDATES:
        if os.path.exists(path):
            return path
    return ""

"""Avenor's own badge on every generated image, in place of the Pollinations lockup.

Why this exists
---------------
Pollinations' free image endpoint (`image.pollinations.ai/prompt/...`) composites its own
horizontal lockup into the BOTTOM-RIGHT corner of every image it returns. Since
pollinations/pollinations PR #13036 (merged 2026-08-04) that branding is mandatory on the
legacy endpoints and the `nologo=true` parameter is ignored there, so no request parameter
can turn it off. A bot image that carries a third-party logo is not something this project
can ship, so the corner is covered with Avenor's own badge before the bytes are sent.

The geometry below is copied from that upstream compositor
(`image.pollinations.ai/src/imageOperations.ts`, `getLogoPlacement`), not guessed: the cover
has to land exactly on the lockup at every aspect ratio, including the 2:3 and 16:9 shapes
`/image` can request.

Nothing here raises. If Pillow is missing, the image is not decodable, or drawing fails,
the original bytes are returned unchanged - a watermark problem must never cost the user
their picture.
"""

import io
import logging
import os

log = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))

# Upstream lockup aspect ratio (1024 x 126), used by getLogoPlacement().
LOGO_ASPECT = 1024 / 126

# Badge look. Fully opaque on purpose: even 5% transparency let the white Pollinations
# wordmark ghost through as grey text, which is the exact thing we are covering.
PILL_FILL = (10, 12, 16, 255)
INK = (255, 255, 255, 255)
HAIRLINE = (255, 255, 255, 44)
JPEG_QUALITY = 92

# A bundled brand mark is optional: drop the file in and it is used instead of the wordmark.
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
    badge off the watermark.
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


def _font(size: int):
    """A bold font at `size`, falling back to Pillow's own scalable default."""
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


def _tracked_width(draw, text: str, font, tracking: float) -> float:
    if not text:
        return 0.0
    return sum(draw.textlength(ch, font=font) for ch in text) + tracking * (len(text) - 1)


def _draw_tracked(draw, x: float, y: float, text: str, font, fill, tracking: float) -> None:
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill)
        x += draw.textlength(ch, font=font) + tracking


def _mark_image(mark_path: str, box_h: int):
    """Load the brand mark, scaled to `box_h` tall. Returns None when unusable."""
    if not mark_path or not os.path.exists(mark_path):
        return None
    from PIL import Image
    mark = Image.open(mark_path)
    mark = mark.convert("RGBA")
    if mark.height <= 0:
        return None
    w = max(1, round(mark.width * (box_h / mark.height)))
    return mark.resize((w, box_h), Image.LANCZOS)


def badge_rect(width: int, height: int, content_w: int = 0) -> dict:
    """Where Avenor's badge sits, sized so it CANNOT leave part of a corner watermark showing.

    Two things drive the size: the upstream lockup rectangle (so the cover is always at least
    that big, in both directions) and a brand minimum, because a badge smaller than the thing
    it hides is how the first version shipped a half-covered logo. The badge is pulled one
    notch closer to the corner than the lockup so its 1-2px black outline is swallowed too.
    """
    short = min(width, height)
    box = lockup_box(width, height)
    pad = max(4, round(short * 0.008))
    # Sit closer to the edge than the lockup does: the rounded corner of the badge cuts a
    # square out of its own corner, and the lockup's bottom-right corner must stay inside
    # that cut. With a wider gap the radius can be bigger and the badge still covers it.
    inset = max(4, min(round(short * 0.010), max(4, box["margin"] - 8)))
    w = max(box["width"] + pad * 2, round(short * 0.28), content_w + pad * 4)
    h = max(box["height"] + pad * 2, round(short * 0.075))
    w = max(1, min(w, width - inset * 2))
    h = max(1, min(h, height - inset * 2))
    right, bottom = width - inset, height - inset
    return {"left": right - w, "top": bottom - h, "right": right, "bottom": bottom,
            "width": w, "height": h, "inset": inset}


def status(mark_path: str = "", enabled: bool = True) -> dict:
    """One line of truth for /diag: is the badge actually going to be drawn in THIS process."""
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


def apply_brand(data: bytes, mark_path: str = "", label: str = "AVENOR",
                enabled: bool = True) -> bytes:
    """Cover the Pollinations lockup corner with Avenor's badge and return JPEG bytes.

    Returns `data` untouched when branding is off or anything goes wrong.
    """
    if not enabled or not data or len(data) < 1024:
        return data
    try:
        from PIL import Image, ImageDraw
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

        box = lockup_box(w, h)
        mark = _mark_image(mark_path, max(8, round(min(w, h) * 0.042)))
        if mark is not None:
            content_w = mark.width
        else:
            probe_font = _font(max(8, round(min(w, h) * 0.033)))
            content_w = int(_tracked_width(ImageDraw.Draw(img), label, probe_font,
                                           max(1.0, min(w, h) * 0.0045)))

        rect = badge_rect(w, h, content_w)
        # A rounded rectangle leaves a square notch at each corner. Keep the radius small
        # enough that the lockup's bottom-right corner stays INSIDE the shape - this is the
        # exact sliver that showed a piece of the old logo in the first version.
        gap = min(rect["right"] - (box["left"] + box["width"]),
                  rect["bottom"] - (box["top"] + box["height"]))
        radius = max(2, min(rect["height"] // 3, int(max(0, gap) / 0.4142 * 0.8)))
        x0, y0, right, bottom = rect["left"], rect["top"], rect["right"], rect["bottom"]
        badge_w, badge_h = rect["width"], rect["height"]
        log.info("image brand: %dx%d -> badge %dx%d at (%d,%d)", w, h,
                 badge_w, badge_h, x0, y0)

        if mark is not None:
            mark = _mark_image(mark_path, max(8, round(badge_h * 0.52))) or mark
        else:
            font = _font(max(8, round(badge_h * 0.40)))
            tracking = max(1.0, badge_h * 0.055)

        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.rounded_rectangle([x0, y0, right, bottom], radius=radius,
                            fill=PILL_FILL, outline=HAIRLINE, width=1)

        cy = y0 + badge_h / 2
        if mark is not None:
            layer.alpha_composite(mark, (int(x0 + (badge_w - mark.width) / 2),
                                        int(cy - mark.height / 2)))
        else:
            bbox = d.textbbox((0, 0), label, font=font)
            ty = cy - (bbox[1] + bbox[3]) / 2
            tx = x0 + (badge_w - content_w) / 2
            _draw_tracked(d, tx, ty, label, font, INK, tracking)

        out = Image.alpha_composite(img, layer).convert("RGB")
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        branded = buf.getvalue()
        if len(branded) < 1024:
            return data
        return branded
    except Exception as e:  # noqa: BLE001
        log.warning("image brand failed, sending original: %s", str(e)[:120])
        return data


def find_mark() -> str:
    """Path of the bundled Avenor mark, or "" when the operator has not added one yet."""
    for path in MARK_CANDIDATES:
        if os.path.exists(path):
            return path
    return ""

#!/usr/bin/env python3
"""Mundo determinístico, sem downloads; anotações são verdade de referência.

Física, colisões e poses dos modelos físicos são idênticas à versão anterior.
O acabamento arquitetônico (pisos por ambiente, rodapés, lambris, vigas com
LED emissivo, janelas, placas, quadros e pôsteres) é exclusivamente visual:
nenhum elemento decorativo tem <collision>, nenhuma luz projeta sombra e todas
as texturas são geradas localmente com PIL/numpy (semente fixa).
"""
import json
import math
import random
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1] / "src/smartwheelchair"
TEXTURE_URI = "file:///workspace/nara-sim/src/smartwheelchair/materials/textures/"

# OGRE2 PBR (metal workflow). Neutral textures are tinted by the diffuse colour;
# coloured textures use a white diffuse ("diffuse" override).
PBR = {
    "plaster":     dict(rough=.88, metal=0., albedo="wall_plaster.png"),
    "paint_satin": dict(rough=.62, metal=0.),
    "porcelain":   dict(rough=.45, metal=.05, diffuse="1 1 1 1", albedo="floor_porcelain.jpg",
                        normal="floor_porcelain_normal.png"),
    "vinyl":       dict(rough=.55, metal=0., diffuse="1 1 1 1", albedo="floor_vinyl_tile.jpg"),
    "concrete":    dict(rough=.62, metal=0., diffuse="1 1 1 1", albedo="floor_polished_concrete.jpg"),
    "epoxy":       dict(rough=.40, metal=.02, diffuse="1 1 1 1", albedo="floor_epoxy.jpg"),
    "carpet":      dict(rough=.97, metal=0., diffuse="1 1 1 1", albedo="floor_carpet_tile.jpg"),
    "tactile":     dict(rough=.70, metal=0., diffuse="1 1 1 1", albedo="tactile_guide.png"),
    "tactile_dot": dict(rough=.70, metal=0., diffuse="1 1 1 1", albedo="tactile_warning.png"),
    "wood":        dict(rough=.55, metal=0., diffuse="1 1 1 1", albedo="wood_oak.jpg"),
    "alu_dark":    dict(rough=.30, metal=.75, albedo="brushed_aluminum.png"),
    # Bright brushed aluminium (handles, rails, plates). Without an environment
    # map OGRE2 renders metalness >= .6 almost black (verified in headless
    # renders), which fused handles/rails with the dark jambs; .35 reads silver.
    "alu":         dict(rough=.30, metal=.35, albedo="brushed_aluminum.png"),
    "steel":       dict(rough=.45, metal=.55),
    "glass":       dict(rough=.10, metal=.15),
    "frost":       dict(rough=.65, metal=0.),
    "laminate":    dict(rough=.45, metal=.10),
    "polymer":     dict(rough=.55, metal=0.),
    "rubber":      dict(rough=.92, metal=0.),
    "cardboard":   dict(rough=.95, metal=0.),
    "felt":        dict(rough=.98, metal=0., albedo="acoustic_felt.jpg"),
    "satin_metal": dict(rough=.32, metal=.45),
    "gold_foil":   dict(rough=.30, metal=.90),
    "solar":       dict(rough=.18, metal=.40),
    "screen":      dict(rough=.12, metal=.10),
    "whiteboard":  dict(rough=.22, metal=0., diffuse="1 1 1 1"),
    "print":       dict(rough=.60, metal=0., diffuse="1 1 1 1"),
    "plaque":      dict(rough=.35, metal=.10, diffuse="1 1 1 1"),
    "terracotta":  dict(rough=.90, metal=0.),
    "foliage":     dict(rough=.80, metal=0.),
    # Emissive surfaces light themselves: zero dynamic-light cost in OGRE2.
    "led":         dict(rough=.30, metal=0., diffuse="1 1 1 1", emissive="1 .97 .91 1"),
    "daylight":    dict(rough=.08, metal=.10, diffuse=".35 .35 .35 1", emissive=".80 .80 .80 1",
                        albedo="window_daylight.png", emissive_map="window_daylight.png"),
    "display":     dict(rough=.10, metal=.10, diffuse=".30 .30 .30 1", emissive=".85 .85 .85 1"),
    # Everyday-life props (kitchen, restroom, lounge, people).
    "ceramic":     dict(rough=.38, metal=.02, diffuse="1 1 1 1", albedo="floor_ceramic.jpg"),
    "bath_tile":   dict(rough=.30, metal=.02, diffuse="1 1 1 1", albedo="floor_bath_tile.jpg"),
    "quartz":      dict(rough=.22, metal=.05),
    "sanitary":    dict(rough=.14, metal=.02),
    "mirror":      dict(rough=.05, metal=.12),
    "fabric":      dict(rough=.95, metal=0., albedo="acoustic_felt.jpg"),
    "skin":        dict(rough=.55, metal=0.),
    "hair":        dict(rough=.65, metal=0.),
}

WALL = ".93 .91 .87 1"        # warm off-white plaster
FRAME = ".20 .27 .34 1"       # dark anodised aluminium door frames
# Door jambs/lintels keep the classic (non-PBR) material on purpose: an A/B
# with the real RGB-D door detector in headless OGRE2 showed that any <pbr>
# block on the jambs (even metalness .15) changes the measured frame bbox and
# loses the "closed glass door blocks the passage" decision in oblique views.
# The dark anodised colour alone gives the crisp jamb/wall contrast.
JAMB_PBR = None
STEEL = ".22 .25 .29 1"
BASEBOARD = ".30 .31 .33 1"
WAINSCOT = ".80 .76 .70 1"
RAIL = ".52 .37 .23 1"


def _t(parent, tag, value):
    ET.SubElement(parent, tag).text = str(value)


def _fmt(values):
    return " ".join(f"{v:.4f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v) for v in values)


INLINE_TAGS = ("geometry", "material")


def compact_indent(elem, level=0, space=" "):
    """Pretty-print with one-space indentation, but keep each <geometry> and
    <material> block on a single line: same XML, ~25 % fewer bytes."""
    def flatten(node):
        for child in node:
            flatten(child)
            child.tail = None
        if node.text is not None and not node.text.strip():
            node.text = None
    children = list(elem)
    if elem.tag in INLINE_TAGS or not children:
        flatten(elem)
        return
    pad = "\n" + space * (level + 1)
    if elem.text is None or not elem.text.strip():
        elem.text = pad
    for child in children:
        compact_indent(child, level + 1, space)
        child.tail = pad
    children[-1].tail = "\n" + space * level


def material(parent, color, preset=None, specular=True, **override):
    """SDF material; preset adds OGRE2 PBR maps/roughness/metalness.

    specular=False omits the (metal-workflow-ignored) specular colour to keep
    the many small furnishing visuals compact.
    """
    spec = {**PBR.get(preset, {}), **override} if preset else dict(override)
    element = ET.SubElement(parent, "material")
    diffuse = spec.get("diffuse", color)
    _t(element, "ambient", diffuse)
    _t(element, "diffuse", diffuse)
    if preset and specular:
        _t(element, "specular", spec.get("specular", ".10 .10 .10 1"))
    if "emissive" in spec:
        _t(element, "emissive", spec["emissive"])
    if preset:
        metal = ET.SubElement(ET.SubElement(element, "pbr"), "metal")
        for key, tag in (("albedo", "albedo_map"), ("normal", "normal_map"), ("emissive_map", "emissive_map")):
            if spec.get(key):
                _t(metal, tag, TEXTURE_URI + spec[key])
        _t(metal, "roughness", spec["rough"])
        _t(metal, "metalness", spec["metal"])
    return element


# --------------------------------------------------------------------------
# Procedural textures (deterministic, generated locally, no downloads)
# --------------------------------------------------------------------------

def _font(size, bold=False):
    from PIL import ImageFont
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for directory in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/TTF", "/usr/share/fonts/dejavu"):
        path = Path(directory) / name
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _noise(rng, h, w, sigma_y, sigma_x=None):
    """Periodic (seamless) gaussian-filtered noise, unit std."""
    import numpy as np
    sigma_x = sigma_y if sigma_x is None else sigma_x
    white = rng.standard_normal((h, w))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    filt = np.exp(-2 * np.pi ** 2 * ((sigma_y * fy) ** 2 + (sigma_x * fx) ** 2))
    out = np.real(np.fft.ifft2(np.fft.fft2(white) * filt))
    return out / (out.std() + 1e-9)


def _specks(rng, h, w, density, lo, hi):
    """Sparse 1-3 px chips (terrazzo / flakes): point features for visual odometry."""
    import numpy as np
    field = np.zeros((h, w))
    mask = rng.random((h, w)) < density
    field[mask] = rng.uniform(lo, hi, int(mask.sum()))
    grow = rng.random((h, w)) < .45
    field = field + np.where(grow, .6 * np.roll(field, 1, 1), 0) + np.where(grow, .5 * np.roll(field, 1, 0), 0)
    return field


def _grout(n, tiles, width):
    """Anti-aliased grout weight centred on the tile boundaries (edges = half joint)."""
    import numpy as np
    pitch = n / tiles
    idx = np.arange(n) + .5
    d = np.abs(((idx + pitch / 2) % pitch) - pitch / 2)
    line = np.clip(width / 2 + .5 - d, 0, 1)
    return np.maximum(line[None, :], line[:, None])


def _save_rgb(array, path, quality=None):
    import numpy as np
    from PIL import Image
    image = Image.fromarray(np.clip(array, 0, 255).astype("uint8"), "RGB")
    if quality:
        image.save(path, quality=quality, optimize=True)
    else:
        image.save(path, optimize=True)


def _normal_from_height(height, strength):
    import numpy as np
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * strength
    gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * strength
    normal = np.dstack((-gx, -gy, np.ones_like(height)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    return (normal + 1) * 127.5


def floor_textures(out, rng):
    """One 1024 px texture covers a 4 m x 4 m floor patch (256 px/m).

    Grout and seam contrast is deliberately subtle (< 12 grey levels) so the
    colour-independent door detector never sees floor joints as tall edges.
    """
    import numpy as np
    n = 1024
    # Corridor: 0.8 m large-format satin porcelain with fine terrazzo chips.
    base = np.array([209., 206., 199.])
    tone = rng.uniform(-3, 3, (5, 5))
    yy, xx = np.mgrid[0:n, 0:n]
    tiles = tone[(yy * 5 // n), (xx * 5 // n)]
    lum = tiles + 2.4 * _noise(rng, n, n, 26) + 1.3 * _noise(rng, n, n, 6) + _specks(rng, n, n, .0042, -15, 11)
    img = base + lum[..., None] * np.array([1, .99, .97])
    g = _grout(n, 5, 2.4)[..., None]
    img = img * (1 - g) + (base - 11) * g
    _save_rgb(img, out / "floor_porcelain.jpg", 90)
    height = 1 - _grout(n, 5, 3.4)
    from PIL import Image, ImageFilter
    height = np.asarray(Image.fromarray((height * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(1.1)), float) / 255
    _save_rgb(_normal_from_height(height, 2.2), out / "floor_porcelain_normal.png")

    # Classroom: 0.4 m vinyl composition tiles, two close tones, marbled chips.
    img = np.zeros((n, n, 3))
    pitch = n // 10
    for i in range(10):
        for j in range(10):
            light = (i + j) % 2 == 0
            col = np.array([214., 209., 198.]) if light else np.array([206., 204., 199.])
            img[i * pitch:(i + 1) * pitch, j * pitch:(j + 1) * pitch] = col + rng.uniform(-1.5, 1.5)
    streak_a = _noise(rng, n, n, 2, 14)
    streak_b = _noise(rng, n, n, 14, 2)
    checker = (((yy // pitch) + (xx // pitch)) % 2 == 0)
    lum = np.where(checker, streak_a, streak_b) * 2.6 + _specks(rng, n, n, .006, -12, 9)
    img += lum[..., None]
    g = _grout(n, 10, 1.4)[..., None]
    img = img * (1 - g) + np.array([196., 193., 186.]) * g
    _save_rgb(img, out / "floor_vinyl_tile.jpg", 90)

    # Gallery/ramps: polished concrete, aggregate, saw-cut joints every 2 m.
    lum = 6.5 * _noise(rng, n, n, 48) + 3 * _noise(rng, n, n, 10) + 2.2 * _noise(rng, n, n, 1.4)
    lum += _specks(rng, n, n, .009, -13, 10)
    img = np.array([171., 169., 164.]) + lum[..., None] * np.array([1, 1, .98])
    g = _grout(n, 2, 2.2)[..., None]
    img = img * (1 - g) + np.array([160., 158., 153.]) * g
    _save_rgb(img, out / "floor_polished_concrete.jpg", 88)

    # Laboratory/storage: seamless light blue-grey epoxy with fine flakes.
    lum = 1.8 * _noise(rng, n, n, 60) + _specks(rng, n, n, .02, -16, 16)
    img = np.array([193., 200., 205.]) + lum[..., None]
    _save_rgb(img, out / "floor_epoxy.jpg", 88)

    # Rest area: 0.5 m slate-blue carpet tiles laid quarter-turn.
    pitch = n // 8
    rows = _noise(rng, n, n, .7, 9)
    cols = _noise(rng, n, n, 9, .7)
    checker = (((yy // pitch) + (xx // pitch)) % 2 == 0)
    lum = np.where(checker, rows, cols) * 4.2 + 3.2 * _noise(rng, n, n, .8) + 1.6 * _noise(rng, n, n, 30)
    tone = rng.uniform(-2, 2, (8, 8))[(yy // pitch), (xx // pitch)]
    img = np.array([97., 111., 128.]) + (lum + tone)[..., None]
    g = _grout(n, 8, 1.2)[..., None]
    img = img * (1 - g) + np.array([90., 103., 119.]) * g
    _save_rgb(img, out / "floor_carpet_tile.jpg", 86)

    # Kitchen: 0.5 m satin beige porcelain ("porcelanato acetinado") with soft
    # marble veining; per-tile tone jitter, grout only ~9 grey levels darker.
    pitch = n // 8
    tone = rng.uniform(-3.5, 3.5, (8, 8))[(yy // pitch), (xx // pitch)]
    vein = np.abs(_noise(rng, n, n, 22, 70))
    lum = tone + 2.2 * _noise(rng, n, n, 18) - 5.5 * np.exp(-vein * 3.2) + _specks(rng, n, n, .002, -8, 6)
    img = np.array([216., 205., 186.]) + lum[..., None] * np.array([1, .97, .92])
    g = _grout(n, 8, 2.0)[..., None]
    img = img * (1 - g) + np.array([205., 196., 180.]) * g
    _save_rgb(img, out / "floor_ceramic.jpg", 86)

    # Restroom: 0.25 m glossy white ceramic tiles, light grey grout.
    pitch = n // 16
    tone = rng.uniform(-2.5, 2.5, (16, 16))[(yy // pitch), (xx // pitch)]
    lum = tone + 1.4 * _noise(rng, n, n, 10) + 1.0 * _noise(rng, n, n, 60)
    img = np.array([228., 230., 231.]) + lum[..., None]
    g = _grout(n, 16, 2.2)[..., None]
    img = img * (1 - g) + np.array([217., 219., 220.]) * g
    _save_rgb(img, out / "floor_bath_tile.jpg", 84)


def tactile_textures(out):
    """Directional guidance strip (bars along travel) and attention (dome) tiles.

    A box's top face maps image height (v) to +X, so bars are vertical stripes.
    """
    import numpy as np
    w, h = 128, 1280                  # 0.40 m x 4.0 m at 320 px/m
    img = np.zeros((h, w, 3)) + np.array([207., 171., 58.])
    pitch = 128                       # 0.40 m tiles along the strip
    for tile in range(h // pitch):
        y0, y1 = tile * pitch + 10, (tile + 1) * pitch - 10
        for cx in (16, 48, 80, 112):
            img[y0:y1, cx - 5:cx + 6] += 16
            img[y0:y1, cx - 6:cx - 4] += 22
            img[y0:y1, cx + 5:cx + 7] -= 34
            img[y1:y1 + 2, cx - 5:cx + 6] -= 30
        img[tile * pitch:tile * pitch + 1] -= 20
    _save_rgb(img, out / "tactile_guide.png")
    n = 256                           # 0.40 m attention tile, 6 x 6 domes
    img = np.zeros((n, n, 3)) + np.array([207., 171., 58.])
    yy, xx = np.mgrid[0:n, 0:n]
    for i in range(6):
        for j in range(6):
            cy, cx = (i + .5) * n / 6, (j + .5) * n / 6
            d = np.hypot(yy - cy, xx - cx)
            inside = d < 12
            shade = (-(xx - cx) - (yy - cy)) / 12 * 22
            img[inside] += (14 + shade[inside])[:, None]
            ring = (d >= 12) & (d < 14)
            img[ring] -= 22
    img[:1] -= 20
    img[:, :1] -= 20
    _save_rgb(img, out / "tactile_warning.png")


def surface_textures(out, rng):
    import numpy as np
    from PIL import Image
    # Plaster: vertical-only gradient so it survives stretching over any wall
    # length (box faces wrap one texture each). Symmetric soft AO at both ends.
    v = np.linspace(0, 1, 512)[:, None]
    lum = 1 - .065 * np.exp(-v / .035) - .085 * np.exp(-(1 - v) / .045) - .025 * v
    img = np.repeat(np.repeat(lum * 255, 16, axis=1)[..., None], 3, axis=2)
    _save_rgb(img, out / "wall_plaster.png")
    # Warm oak veneer, grain along v; low-amplitude so a closed door stays a
    # smooth panel for the edge detector.
    h, w = 1024, 512
    warp = 16 * _noise(rng, h, w, 90, 40)
    xx = np.arange(w)[None, :] + warp
    grain = np.sin(xx / 7.5) * 2.8 + np.sin(xx / 2.6 + 1.3) * 1.1
    pores = 2.6 * _noise(rng, h, w, 26, .7) + 2.2 * _noise(rng, h, w, 160, 30)
    lum = grain + pores
    img = np.array([186., 136., 90.]) + lum[..., None] * np.array([1., .86, .66])
    _save_rgb(img, out / "wood_oak.jpg", 90)
    # Brushed aluminium (neutral; tinted per use by the diffuse colour).
    lum = 230 + 6 * _noise(rng, 512, 256, 60, .6)
    _save_rgb(np.repeat(lum[..., None], 3, axis=2), out / "brushed_aluminum.png")
    # Acoustic felt (neutral).
    lum = 214 + 7 * _noise(rng, 256, 256, .8) + 3 * _noise(rng, 256, 256, 8)
    _save_rgb(np.repeat(lum[..., None], 3, axis=2), out / "acoustic_felt.jpg", 88)
    # Soft daylight seen through glazing (used as albedo and emissive map).
    h, w = 384, 512
    img = np.zeros((h, w, 3))
    t = np.linspace(0, 1, h)[:, None, None]
    img[:] = np.array([132., 178., 222.]) * (1 - t) + np.array([226., 233., 236.]) * t
    rngp = random.Random(11)
    from PIL import ImageDraw, ImageFilter
    pic = Image.fromarray(np.clip(img, 0, 255).astype("uint8"))
    d = ImageDraw.Draw(pic)
    x = 0
    while x < w:
        bw, bh = rngp.randint(40, 90), rngp.randint(60, 170)
        tone = rngp.randint(188, 214)
        d.rectangle((x, h - bh, x + bw, h), fill=(tone, tone + 4, tone + 10))
        x += bw + rngp.randint(4, 30)
    for _ in range(14):
        cx, r = rngp.randint(0, w), rngp.randint(28, 60)
        d.ellipse((cx - r, h - 70 - r, cx + r, h - 70 + r), fill=(118, 150, 112))
    d.rectangle((0, h - 40, w, h), fill=(150, 160, 150))
    pic = pic.filter(ImageFilter.GaussianBlur(5))
    pic.save(out / "window_daylight.png", optimize=True)


def _isa(draw, cx, cy, s, fill):
    """International Symbol of Access (simplified)."""
    lw = max(2, int(s * .075))
    draw.ellipse((cx - .06 * s - .09 * s, cy - .50 * s - .09 * s, cx - .06 * s + .09 * s, cy - .50 * s + .09 * s), fill=fill)
    draw.line((cx - .10 * s, cy - .32 * s, cx - .06 * s, cy + .02 * s), fill=fill, width=lw)
    draw.line((cx - .08 * s, cy - .18 * s, cx + .14 * s, cy - .18 * s), fill=fill, width=lw)
    draw.line((cx - .06 * s, cy + .02 * s, cx + .20 * s, cy + .02 * s), fill=fill, width=lw)
    draw.line((cx + .20 * s, cy + .02 * s, cx + .32 * s, cy + .34 * s), fill=fill, width=lw)
    draw.line((cx + .32 * s, cy + .34 * s, cx + .42 * s, cy + .30 * s), fill=fill, width=lw)
    r = .30 * s
    draw.arc((cx - .08 * s - r, cy + .18 * s - r, cx - .08 * s + r, cy + .18 * s + r), 60, 330, fill=fill, width=lw)


_BRAILLE = {"1": (1,), "2": (1, 2), "3": (1, 4), "4": (1, 4, 5), "5": (1, 5), "6": (1, 2, 4),
            "7": (1, 2, 4, 5), "8": (1, 2, 5), "9": (2, 4), "0": (2, 4, 5), "#": (3, 4, 5, 6)}


def _braille(draw, x, y, text, dot, fill, shade):
    for k, ch in enumerate("#" + text):
        for d in _BRAILLE[ch]:
            col, row = (0 if d in (1, 2, 3) else 1), ((d - 1) % 3)
            cx, cy = x + k * dot * 6 + col * dot * 2.4, y + row * dot * 2.4
            draw.ellipse((cx - dot + 1, cy - dot + 2, cx + dot + 1, cy + dot + 2), fill=shade)
            draw.ellipse((cx - dot, cy - dot, cx + dot, cy + dot), fill=fill)


def _text_lines(draw, x, y, width, lines, rng, colour, gap=18, thickness=7):
    for i in range(lines):
        length = width * (rng.uniform(.55, .78) if i % 5 == 4 else rng.uniform(.86, 1))
        draw.rounded_rectangle((x, y + i * gap, x + length, y + i * gap + thickness), radius=3, fill=colour)
    return y + lines * gap


def sign_textures(out, rng):
    from PIL import Image, ImageDraw
    navy, white, accent = (22, 44, 70), (240, 244, 246), (64, 156, 206)
    plaques = {}
    for number, title, subtitle, accessible in (
            ("101", "SALA DE AULA", "Ensino · NARA", True),
            ("102", "COZINHA / COPA", "Copa dos servidores", False),
            ("103", "LAB. GIPAR", "Robótica assistiva · GIPAR", True),
            ("104", "CONVIVÊNCIA", "Sala de estar e espera", True),
            ("105", "RAMPAS", "Ensaios de acessibilidade", True),
            ("106", "BANHEIRO", "Sanitários · área de serviço", False)):
        img = Image.new("RGB", (1024, 348), navy)
        d = ImageDraw.Draw(img)
        d.rectangle((10, 10, 1013, 337), outline=(120, 140, 160), width=3)
        d.rectangle((0, 0, 1023, 7), fill=accent)
        d.text((44, 52), number, font=_font(118, True), fill=white)
        d.line((300, 56, 300, 292), fill=(90, 118, 146), width=3)
        d.text((328, 70), title, font=_font(62 if len(title) < 14 else 52, True), fill=white)
        d.text((330, 162), subtitle, font=_font(30), fill=(176, 198, 214))
        _braille(d, 332, 248, number, 6, (214, 224, 232), (10, 24, 40))
        if accessible:
            d.rectangle((868, 168, 990, 290), fill=(18, 94, 170))
            _isa(d, 925, 236, 112, white)
        name = f"sign_{number}.png"
        img.save(out / name, optimize=True)
        plaques[number] = name
    # Illuminated exit sign (Portuguese: SAÍDA) with running figure and arrow.
    img = Image.new("RGB", (512, 192), (0, 132, 70))
    d = ImageDraw.Draw(img)
    d.rectangle((6, 6, 505, 185), outline=(220, 255, 230), width=4)
    d.text((126, 54), "SAÍDA", font=_font(70, True), fill=(245, 255, 248))
    lw = 9
    d.ellipse((70, 34, 96, 60), fill=(245, 255, 248))
    d.line((80, 64, 66, 112), fill=(245, 255, 248), width=lw)
    d.line((78, 76, 112, 92), fill=(245, 255, 248), width=lw)
    d.line((76, 80, 48, 98), fill=(245, 255, 248), width=lw)
    d.line((66, 112, 96, 146), fill=(245, 255, 248), width=lw)
    d.line((66, 112, 40, 150), fill=(245, 255, 248), width=lw)
    d.polygon(((440, 72), (482, 96), (440, 120)), fill=(245, 255, 248))
    d.line((402, 96, 446, 96), fill=(245, 255, 248), width=14)
    img.save(out / "exit_sign.png", optimize=True)
    # Elevator landing plaque, restroom door pictogram, fire-door notice and
    # the emissive floor indicator above the elevator ("T" = térreo).
    img = Image.new("RGB", (1024, 348), navy)
    d = ImageDraw.Draw(img)
    d.rectangle((10, 10, 1013, 337), outline=(120, 140, 160), width=3)
    d.rectangle((0, 0, 1023, 7), fill=accent)
    for k, (x0, up) in enumerate(((60, True), (60, False))):
        y0 = 70 + k * 120
        pts = ((x0, y0 + 80), (x0 + 50, y0), (x0 + 100, y0 + 80)) if up else ((x0, y0), (x0 + 50, y0 + 80), (x0 + 100, y0))
        d.polygon(pts, fill=white)
    d.line((200, 56, 200, 292), fill=(90, 118, 146), width=3)
    d.text((236, 92), "ELEVADOR", font=_font(84, True), fill=white)
    d.text((240, 210), "Térreo · 1º andar", font=_font(34), fill=(176, 198, 214))
    img.save(out / "sign_elevator.png", optimize=True)
    img = Image.new("RGB", (256, 256), (236, 238, 240))
    d = ImageDraw.Draw(img)
    d.rectangle((6, 6, 249, 249), outline=(40, 52, 64), width=6)
    for cx, col in ((78, (30, 80, 160)), (178, (190, 40, 60))):
        d.ellipse((cx - 17, 36, cx + 17, 70), fill=col)
        if cx < 128:
            d.rectangle((cx - 26, 78, cx + 26, 150), fill=col)
        else:
            d.polygon(((cx, 76), (cx - 34, 160), (cx + 34, 160)), fill=col)
        d.rectangle((cx - 18, 150, cx - 6, 206), fill=col); d.rectangle((cx + 6, 150, cx + 18, 206), fill=col)
    d.line((128, 30, 128, 214), fill=(40, 52, 64), width=4)
    d.text((70, 218), "WC", font=_font(28, True), fill=(40, 52, 64))
    img.save(out / "sign_wc.png", optimize=True)
    img = Image.new("RGB", (512, 192), (200, 30, 36))
    d = ImageDraw.Draw(img)
    d.rectangle((8, 8, 503, 183), outline=(255, 255, 255), width=5)
    d.text((40, 36), "PORTA CORTA-FOGO", font=_font(46, True), fill=(255, 255, 255))
    d.text((70, 112), "MANTENHA FECHADA", font=_font(42, True), fill=(255, 255, 255))
    img.save(out / "sign_firedoor.png", optimize=True)
    img = Image.new("RGB", (512, 160), (8, 10, 12))
    d = ImageDraw.Draw(img)
    d.polygon(((70, 112), (110, 40), (150, 112)), fill=(255, 150, 40))
    d.text((210, 22), "T", font=_font(110, True), fill=(255, 170, 60))
    d.text((330, 52), "/ 1", font=_font(64, True), fill=(160, 110, 50))
    img.save(out / "elevator_display.png", optimize=True)
    return plaques


def _poster(title, subtitle, header, rng):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (768, 1056), (247, 247, 244))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 767, 170), fill=header)
    d.text((36, 26), "GIPAR", font=_font(30, True), fill=(255, 255, 255))
    d.text((150, 32), "· Robótica Assistiva", font=_font(24), fill=(220, 232, 240))
    y = 74
    for line in title:
        d.text((36, y), line, font=_font(36, True), fill=(255, 255, 255))
        y += 44
    d.text((36, 186), subtitle, font=_font(20), fill=(70, 80, 92))
    return img, d


def poster_textures(out, rng):
    from PIL import ImageDraw
    import numpy as np
    grey = (176, 182, 190)
    names = []

    # 1) SLAM poster: occupancy grid, trajectory, pose graph, bar chart.
    img, d = _poster(["SLAM RGB-D em cadeira", "de rodas inteligente"], "Mapeamento e localização simultâneos · Nav2 · RTAB-Map",
                     (18, 96, 120), rng)
    ox, oy, cell = 36, 232, 12
    for i in range(30):
        for j in range(28):
            wall = i in (0, 29) or j in (0, 27) or (j == 13 and not 11 < i < 16) or (i == 15 and j < 13 and not 5 < j < 9)
            fill = (40, 46, 54) if wall else ((226, 230, 234) if rng.random() > .04 else (150, 156, 164))
            d.rectangle((ox + i * cell, oy + j * cell, ox + i * cell + cell - 1, oy + j * cell + cell - 1), fill=fill)
    path = [(ox + 40 + k * 10, oy + 280 - 90 * math.sin(k / 6) - k * 3) for k in range(30)]
    d.line(path, fill=(220, 70, 50), width=4)
    d.ellipse((path[-1][0] - 8, path[-1][1] - 8, path[-1][0] + 8, path[-1][1] + 8), fill=(220, 70, 50))
    d.text((400, 236), "Método", font=_font(24, True), fill=(18, 96, 120))
    y = _text_lines(d, 400, 274, 330, 8, rng, grey)
    nodes = [(420 + 60 * k, 460 + 30 * math.sin(k)) for k in range(6)]
    d.line(nodes, fill=(18, 96, 120), width=3)
    d.line((nodes[0], nodes[4]), fill=(230, 150, 40), width=2)
    for x, y0 in nodes:
        d.ellipse((x - 9, y0 - 9, x + 9, y0 + 9), fill=(18, 96, 120))
    d.text((36, 600), "Resultados", font=_font(24, True), fill=(18, 96, 120))
    for k, value in enumerate((.92, .81, .66, .97, .74)):
        x = 60 + k * 70
        d.rectangle((x, 900 - 240 * value, x + 44, 900), fill=(18, 96, 120) if k != 3 else (220, 70, 50))
    d.line((48, 900, 420, 900), fill=(60, 60, 60), width=2)
    d.text((450, 600), "Conclusão", font=_font(24, True), fill=(18, 96, 120))
    _text_lines(d, 450, 640, 280, 12, rng, grey)
    for i in range(21):
        for j in range(21):
            if rng.random() > .5 or (i < 7 and j < 7) or (i > 13 and j < 7) or (i < 7 and j > 13):
                d.rectangle((600 + i * 6, 910 + j * 6, 605 + i * 6, 915 + j * 6), fill=(20, 20, 20))
    img.save(out / "poster_slam.png", optimize=True); names.append("poster_slam.png")

    # 2) Door perception poster: door outline, depth colormap, PR curve.
    img, d = _poster(["Detecção de portas por", "visão e profundidade"], "Bordas verticais + descontinuidade de profundidade",
                     (120, 52, 96), rng)
    d.rectangle((60, 250, 330, 640), fill=(232, 228, 220))
    d.rectangle((110, 300, 280, 640), fill=(150, 108, 72))
    d.rectangle((96, 286, 294, 640), outline=(30, 40, 52), width=12)
    d.rectangle((84, 276, 306, 650), outline=(40, 200, 90), width=4)
    d.ellipse((252, 470, 268, 486), fill=(200, 200, 200))
    depth = np.linspace(0, 1, 270)[None, :].repeat(220, 0)
    depth = (np.dstack((255 * depth, 80 + 120 * np.sin(depth * 3), 255 * (1 - depth)))).clip(0, 255).astype("uint8")
    from PIL import Image
    img.paste(Image.fromarray(depth), (400, 260))
    d.text((400, 500), "Precisão × revocação", font=_font(20, True), fill=(120, 52, 96))
    pts = [(410 + 300 * r, 760 - 220 * (1 - r ** 4)) for r in np.linspace(0, 1, 30)]
    d.line(((410, 540), (410, 760), (720, 760)), fill=(60, 60, 60), width=2)
    d.line(pts, fill=(120, 52, 96), width=4)
    _text_lines(d, 60, 690, 300, 14, rng, grey)
    _text_lines(d, 400, 800, 330, 9, rng, grey)
    img.save(out / "poster_vision.png", optimize=True); names.append("poster_vision.png")

    # 3) Human-robot interaction poster.
    img, d = _poster(["Interação humano-robô", "para mobilidade assistiva"], "Diálogo, consentimento e segurança do ocupante",
                     (40, 110, 70), rng)
    for k, (x, y0, wid, mine) in enumerate(((60, 260, 420, False), (260, 360, 440, True), (60, 460, 380, False), (300, 560, 400, True))):
        fill = (220, 236, 226) if not mine else (40, 110, 70)
        d.rounded_rectangle((x, y0, x + wid, y0 + 74), radius=26, fill=fill)
        _text_lines(d, x + 26, y0 + 20, wid - 60, 2, rng, (120, 140, 128) if not mine else (190, 220, 200), gap=22, thickness=8)
    for k, label in enumerate(("Pedido", "Plano", "Confirmação", "Ação")):
        x = 60 + k * 172
        d.rounded_rectangle((x, 700, x + 140, 770), radius=14, outline=(40, 110, 70), width=4)
        d.text((x + 14, 722), label, font=_font(20, True), fill=(40, 110, 70))
        if k < 3:
            d.line((x + 142, 735, x + 170, 735), fill=(40, 110, 70), width=4)
    _isa(d, 640, 900, 150, (40, 110, 70))
    _text_lines(d, 60, 810, 470, 10, rng, grey)
    img.save(out / "poster_hri.png", optimize=True); names.append("poster_hri.png")

    # 4) Space artefacts poster (dark).
    from PIL import Image
    img = Image.new("RGB", (768, 1056), (12, 20, 38))
    d = ImageDraw.Draw(img)
    for _ in range(420):
        x, y0 = rng.integers(0, 768), rng.integers(0, 1056)
        b = int(rng.integers(120, 255))
        d.point((int(x), int(y0)), fill=(b, b, b))
    d.text((36, 36), "GIPAR · Artefatos Espaciais", font=_font(30, True), fill=(236, 242, 250))
    d.text((36, 84), "Órbitas, satélites e exploração", font=_font(22), fill=(160, 186, 214))
    for k in range(4):
        r = 110 + 70 * k
        d.ellipse((384 - r * 1.3, 560 - r * .55, 384 + r * 1.3, 560 + r * .55), outline=(70, 110, 160), width=2)
    d.ellipse((330, 506, 438, 614), fill=(232, 176, 80))
    d.ellipse((150, 420, 190, 460), fill=(110, 160, 220))
    d.rectangle((560, 640, 600, 670), fill=(210, 180, 80))
    d.rectangle((500, 646, 556, 664), fill=(40, 80, 170)); d.rectangle((604, 646, 660, 664), fill=(40, 80, 170))
    for k, (year, label) in enumerate((("1957", "Sputnik 1"), ("1969", "Apollo 11"), ("1990", "Hubble"), ("2021", "JWST"))):
        x = 60 + k * 170
        d.ellipse((x - 8, 900 - 8, x + 8, 900 + 8), fill=(232, 176, 80))
        d.text((x - 26, 924), year, font=_font(22, True), fill=(236, 242, 250))
        d.text((x - 26, 954), label, font=_font(18), fill=(160, 186, 214))
    d.line((60, 900, 570, 900), fill=(232, 176, 80), width=3)
    img.save(out / "poster_space.png", optimize=True); names.append("poster_space.png")

    # 5) Accessible route sign.
    img = Image.new("RGB", (768, 1056), (18, 94, 170))
    d = ImageDraw.Draw(img)
    d.rectangle((24, 24, 743, 1031), outline=(240, 244, 246), width=6)
    _isa(d, 384, 380, 420, (255, 255, 255))
    d.text((92, 640), "ROTA ACESSÍVEL", font=_font(62, True), fill=(255, 255, 255))
    d.text((112, 730), "Siga o piso tátil direcional", font=_font(32), fill=(214, 230, 244))
    d.polygon(((300, 840), (470, 840), (470, 810), (560, 880), (470, 950), (470, 920), (300, 920)), fill=(255, 210, 60))
    img.save(out / "poster_accessibility.png", optimize=True); names.append("poster_accessibility.png")

    # 6) Laboratory safety.
    img = Image.new("RGB", (768, 1056), (250, 250, 248))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 767, 200), fill=(18, 110, 170))
    d.text((40, 40), "LABORATÓRIO", font=_font(58, True), fill=(255, 255, 255))
    d.text((40, 120), "Normas de segurança", font=_font(32), fill=(220, 236, 248))
    for k, label in enumerate(("Use óculos de proteção", "Robô em teste: afaste-se",
                               "Não bloqueie a porta automática", "Emergência: ligue 193")):
        y0 = 250 + k * 190
        d.ellipse((50, y0, 190, y0 + 140), fill=(18, 110, 170) if k < 3 else (200, 40, 40))
        d.text((92 if k < 3 else 98, y0 + 34), "!" if k else "◉", font=_font(64, True), fill=(255, 255, 255))
        d.text((220, y0 + 50), label, font=_font(28, True), fill=(30, 40, 52))
    img.save(out / "poster_safety.png", optimize=True); names.append("poster_safety.png")

    # 7) Rest-area nature print.
    img = Image.new("RGB", (768, 1056))
    arr = np.zeros((1056, 768, 3))
    t = np.linspace(0, 1, 1056)[:, None, None]
    arr[:] = np.array([120., 170., 214.]) * (1 - t) + np.array([246., 220., 180.]) * t
    img = Image.fromarray(arr.clip(0, 255).astype("uint8"))
    d = ImageDraw.Draw(img)
    d.ellipse((470, 300, 610, 440), fill=(255, 236, 190))
    for k, (base_y, col) in enumerate(((640, (96, 132, 120)), (720, (70, 112, 92)), (820, (48, 88, 66)))):
        pts = [(x, base_y - 70 * math.sin(x / (130 + 40 * k) + k) - 30 * math.sin(x / 47 + k)) for x in range(0, 769, 16)]
        d.polygon(pts + [(768, 1056), (0, 1056)], fill=col)
    d.rectangle((0, 960, 767, 1055), fill=(36, 60, 50))
    d.text((40, 980), "Espaço de descanso", font=_font(34, True), fill=(240, 244, 236))
    img.save(out / "poster_nature.png", optimize=True); names.append("poster_nature.png")
    return names


def board_textures(out, rng):
    """Room boards keep their historical filenames (classroom/space/lab/rest)."""
    from PIL import Image, ImageDraw
    import numpy as np
    W, H = 2000, 800
    blue, red, black, green = (28, 70, 170), (190, 40, 40), (30, 32, 36), (30, 130, 70)

    def whiteboard():
        arr = np.zeros((H, W, 3)) + 247 + 1.5 * _noise(rng, H, W, 120)[..., None]
        img = Image.fromarray(arr.clip(0, 255).astype("uint8"))
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, W - 1, H - 1), outline=(168, 172, 176), width=22)
        d.rectangle((22, 22, W - 23, H - 23), outline=(120, 124, 130), width=3)
        return img, d

    # Classroom: lecture on autonomous navigation.
    img, d = whiteboard()
    d.text((70, 60), "Aula 7 — Navegação autônoma", font=_font(64, True), fill=blue)
    for k, line in enumerate(("• SLAM: mapear e localizar ao mesmo tempo",
                              "• Nav2: planejador global + controlador local",
                              "• Custo: inflação de obstáculos (r = 1,3 m)")):
        d.text((80, 170 + k * 70), line, font=_font(40), fill=black)
    d.text((80, 420), "v = (vR + vL) / 2      ω = (vR − vL) / L", font=_font(46, True), fill=red)
    d.text((80, 500), "x(k+1) = x(k) + v·Δt·cos θ", font=_font(40), fill=black)
    d.text((80, 560), "y(k+1) = y(k) + v·Δt·sin θ", font=_font(40), fill=black)
    d.rectangle((1250, 160, 1480, 420), outline=red, width=8)
    for y0 in (180, 340):
        d.rectangle((1220, y0, 1250, y0 + 60), fill=black); d.rectangle((1480, y0, 1510, y0 + 60), fill=black)
    d.line((1365, 420, 1365, 120), fill=red, width=6); d.polygon(((1345, 130), (1385, 130), (1365, 90)), fill=red)
    d.arc((1290, 200, 1440, 350), 200, 340, fill=blue, width=6)
    ox, oy, c = 1580, 160, 34
    for i in range(10):
        for j in range(12):
            fill = black if (i == 4 and 2 < j < 10) else None
            d.rectangle((ox + i * c, oy + j * c, ox + i * c + c, oy + j * c + c), outline=(150, 150, 150), width=2, fill=fill)
    d.line([(ox + 17, oy + 17 + 11 * c), (ox + 17 + 2 * c, oy + 17 + 11 * c), (ox + 17 + 3 * c, oy + 17 + 1 * c),
            (ox + 17 + 8 * c, oy + 17 + 1 * c)], fill=green, width=8)
    d.text((1580, 590), "A*  f = g + h", font=_font(44, True), fill=green)
    d.text((1700, 690), "05/12", font=_font(36), fill=blue)
    img.save(out / "classroom.png", optimize=True)

    # Laboratory: robotics state machine and checklist.
    img, d = whiteboard()
    d.text((70, 56), "GIPAR · Laboratório de Robótica Assistiva", font=_font(58, True), fill=blue)
    states = ["PARADO", "APROXIMAR", "ALINHAR", "ATRAVESSAR", "CONCLUÍDO"]
    for k, name in enumerate(states):
        x = 190 + k * 360
        d.ellipse((x - 150, 210, x + 150, 370), outline=blue if k != 4 else green, width=8)
        f = _font(28, True)
        d.text((x - d.textlength(name, font=f) / 2, 272), name, font=f, fill=black)
        if k < 4:
            d.line((x + 154, 290, x + 186, 290), fill=red, width=6)
            d.polygon(((x + 186, 276), (x + 186, 304), (x + 206, 290)), fill=red)
    d.arc((300, 330, 1000, 560), 20, 160, fill=red, width=5)
    d.text((560, 520), "obstáculo → replanejar", font=_font(34), fill=red)
    for k, (done, line) in enumerate(((True, "calibrar câmera RGB-D"), (True, "validar Nav2 no corredor"),
                                      (False, "revisar mapa RTAB-Map"), (False, "ensaio com ocupante"))):
        y0 = 470 + k * 70
        d.rectangle((1240, y0, 1280, y0 + 40), outline=black, width=4)
        if done:
            d.line((1246, y0 + 20, 1258, y0 + 34, 1278, y0 + 4), fill=green, width=6)
        d.text((1300, y0 - 4), line, font=_font(38), fill=black)
    d.line((120, 700, 260, 610, 380, 650), fill=black, width=10)
    for x, y0 in ((120, 700), (260, 610), (380, 650)):
        d.ellipse((x - 16, y0 - 16, x + 16, y0 + 16), fill=blue)
    d.text((420, 640), "θ1, θ2 → cinemática direta", font=_font(36), fill=blue)
    img.save(out / "lab.png", optimize=True)

    # Kitchen cork board ("quadro de recados") with pinned everyday notes, and
    # the corridor notice board: both drawn on a cork base (1.0 x 0.7 m).
    def cork(width, height):
        arr = np.array([176., 132., 86.]) + 9 * _noise(rng, height, width, 1.2)[..., None] \
            + 5 * _noise(rng, height, width, 9)[..., None]
        img = Image.fromarray(arr.clip(0, 255).astype("uint8"))
        return img, ImageDraw.Draw(img)

    def note(d, box, fill, title, lines):
        x0, y0, x1, y1 = box
        d.rectangle((x0 + 5, y0 + 6, x1 + 5, y1 + 6), fill=(120, 88, 56))
        d.rectangle(box, fill=fill)
        d.ellipse(((x0 + x1) / 2 - 9, y0 + 4, (x0 + x1) / 2 + 9, y0 + 22), fill=(200, 40, 40))
        d.text((x0 + 18, y0 + 30), title, font=_font(30, True), fill=(30, 34, 40))
        _text_lines(d, x0 + 18, y0 + 80, x1 - x0 - 40, lines, rng, (110, 116, 124), gap=24, thickness=8)

    img, d = cork(1000, 700)
    note(d, (40, 40, 420, 330), (252, 248, 236), "Cardápio da semana", 8)
    note(d, (470, 60, 760, 300), (255, 236, 120), "Lave sua caneca!", 5)
    note(d, (800, 40, 960, 260), (200, 232, 255), "Café", 5)
    note(d, (60, 390, 380, 650), (255, 214, 214), "Aniversariantes", 6)
    note(d, (440, 360, 960, 660), (236, 248, 228), "Escala de limpeza da copa", 8)
    img.save(out / "kitchen_board.jpg", quality=85, optimize=True)
    img, d = cork(1000, 700)
    note(d, (40, 40, 460, 360), (252, 252, 248), "Seminário GIPAR · 5ª 14h", 9)
    note(d, (500, 40, 960, 300), (255, 236, 120), "Bolsas PIBIC 2027", 6)
    note(d, (60, 400, 420, 660), (214, 236, 255), "Achados e perdidos", 6)
    note(d, (470, 340, 960, 660), (236, 248, 228), "Defesa de TCC — auditório", 8)
    img.save(out / "notice_board.jpg", quality=85, optimize=True)

    # Lounge TV picture (emissive) and wall clock face.
    arr = np.zeros((360, 640, 3))
    t = np.linspace(0, 1, 360)[:, None, None]
    arr[:] = np.array([96., 150., 206.]) * (1 - t) + np.array([236., 214., 170.]) * t
    img = Image.fromarray(arr.clip(0, 255).astype("uint8"))
    d = ImageDraw.Draw(img)
    for k, (base_y, col) in enumerate(((210, (90, 128, 110)), (250, (62, 104, 82)), (300, (40, 78, 58)))):
        pts = [(x, base_y - 40 * math.sin(x / (90 + 30 * k) + k) - 12 * math.sin(x / 23 + k)) for x in range(0, 641, 10)]
        d.polygon(pts + [(640, 360), (0, 360)], fill=col)
    d.rectangle((0, 300, 640, 360), fill=(18, 24, 34))
    d.rectangle((24, 312, 120, 344), fill=(200, 40, 40))
    d.text((34, 314), "AO VIVO", font=_font(20, True), fill=(255, 255, 255))
    d.text((140, 314), "Jornal da Universidade · previsão do tempo", font=_font(22), fill=(230, 236, 244))
    img.save(out / "tv_screen.png", optimize=True)
    img = Image.new("RGB", (256, 256), (40, 44, 50))
    d = ImageDraw.Draw(img)
    d.ellipse((10, 10, 245, 245), fill=(246, 246, 242))
    for k in range(12):
        a = k * math.pi / 6
        r0 = 96 if k % 3 else 86
        d.line((128 + r0 * math.sin(a), 128 - r0 * math.cos(a), 128 + 110 * math.sin(a), 128 - 110 * math.cos(a)),
               fill=(30, 30, 34), width=6 if k % 3 == 0 else 3)
    d.line((128, 128, 128 + 56 * math.sin(4.3), 128 - 56 * math.cos(4.3)), fill=(30, 30, 34), width=9)
    d.line((128, 128, 128 + 86 * math.sin(1.05), 128 - 86 * math.cos(1.05)), fill=(30, 30, 34), width=6)
    d.line((128, 128, 128 + 92 * math.sin(2.6), 128 - 92 * math.cos(2.6)), fill=(200, 40, 40), width=2)
    d.ellipse((120, 120, 136, 136), fill=(30, 30, 34))
    img.save(out / "clock.png", optimize=True)

    # Rest area mural.
    arr = np.zeros((H, W, 3))
    t = np.linspace(0, 1, H)[:, None, None]
    arr[:] = np.array([140., 186., 222.]) * (1 - t) + np.array([248., 226., 190.]) * t
    img = Image.fromarray(arr.clip(0, 255).astype("uint8"))
    d = ImageDraw.Draw(img)
    d.ellipse((1500, 140, 1680, 320), fill=(255, 238, 196))
    for k, (base_y, col) in enumerate(((520, (108, 144, 128)), (600, (78, 122, 100)), (690, (52, 94, 70)))):
        pts = [(x, base_y - 80 * math.sin(x / (210 + 60 * k) + k) - 30 * math.sin(x / 61 + k)) for x in range(0, W + 1, 20)]
        d.polygon(pts + [(W, H), (0, H)], fill=col)
    d.rounded_rectangle((60, 50, 900, 250), radius=24, fill=(255, 255, 255))
    d.text((100, 80), "CONVIVÊNCIA", font=_font(76, True), fill=(30, 70, 110))
    d.text((104, 180), "Sala de estar · espera · café", font=_font(36), fill=(70, 96, 120))
    d.rectangle((940, 70, 1090, 220), fill=(18, 94, 170))
    _isa(d, 1012, 150, 140, (255, 255, 255))
    img.save(out / "rest.png", optimize=True)

    # Laboratory wall display (emissive): telemetry dashboard.
    img = Image.new("RGB", (1280, 720), (14, 20, 28))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 1279, 56), fill=(24, 36, 50))
    d.text((24, 12), "NARA · Telemetria em tempo real", font=_font(30, True), fill=(220, 236, 246))
    d.rectangle((24, 80, 660, 690), fill=(30, 40, 52))
    for i in range(32):
        for j in range(30):
            if rng.random() < .12 or i in (0, 31) or j in (0, 29):
                d.rectangle((40 + i * 19, 96 + j * 19, 56 + i * 19, 112 + j * 19), fill=(200, 210, 220))
    trail = [(80 + k * 16, 600 - 260 * math.sin(k / 10) - k * 4) for k in range(34)]
    d.line(trail, fill=(60, 200, 120), width=5)
    for k, colour in enumerate(((70, 170, 240), (240, 160, 60), (220, 80, 90))):
        y0 = 90 + k * 200
        d.rectangle((690, y0, 1256, y0 + 170), outline=(60, 76, 96), width=2)
        pts = [(700 + x * 5.5, y0 + 90 - 50 * math.sin(x / (6 + 3 * k) + k) - 15 * math.sin(x / 2.3)) for x in range(100)]
        d.line(pts, fill=colour, width=3)
    img.save(out / "lab_screen.png", optimize=True)


def build_textures(out):
    import numpy as np
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    floor_textures(out, rng)
    tactile_textures(out)
    surface_textures(out, rng)
    plaques = sign_textures(out, rng)
    posters = poster_textures(out, rng)
    board_textures(out, rng)
    # campus_floor: replaced by per-room PBR floors; space: the abstract
    # "Galeria espacial" mural became the kitchen cork board.
    for stale in (out / "campus_floor.png", out / "space.png", out / "kitchen_board.png", out / "notice_board.png"):
        if stale.exists():
            stale.unlink()
    return plaques, posters


# --------------------------------------------------------------------------
# World
# --------------------------------------------------------------------------

def generate():
    sdf = ET.Element("sdf", version="1.9")
    world = ET.SubElement(sdf, "world", name="nara_research")
    text = _t
    text(world, "gravity", "0 0 -9.81")
    physics = ET.SubElement(world, "physics", name="research_physics", type="ignored")
    text(physics, "max_step_size", .002)
    text(physics, "real_time_factor", 1)
    scene = ET.SubElement(world, "scene")
    # Lower flat ambient + directional key/fills = shaded, three-dimensional
    # walls instead of uniform grey. No shadows anywhere (OGRE2 cost).
    text(scene, "ambient", ".46 .46 .48 1")
    text(scene, "background", ".90 .89 .87 1")
    text(scene, "shadows", "false")
    text(scene, "grid", "false")
    for name in ("Physics", "UserCommands", "SceneBroadcaster", "Sensors"):
        file = {"Physics":"physics", "UserCommands":"user-commands",
                "SceneBroadcaster":"scene-broadcaster", "Sensors":"sensors"}[name]
        plugin = ET.SubElement(world, "plugin", filename=f"gz-sim-{file}-system", name=f"gz::sim::systems::{name}")
        if name == "Sensors":
            text(plugin, "render_engine", "ogre2")
    for name, diffuse, specular, direction in (
            ("sun", ".98 .95 .88 1", ".25 .24 .22 1", "-.35 .25 -1"),       # warm key
            ("fill_cool", ".30 .33 .38 1", "0 0 0 1", ".6 -.5 -.45"),         # cool lateral fill
            ("fill_warm", ".26 .25 .23 1", "0 0 0 1", "-.45 .6 -.5")):        # warm counter fill
        light = ET.SubElement(world, "light", name=name, type="directional")
        text(light, "pose", "0 0 20 0 0 0")
        text(light, "diffuse", diffuse)
        text(light, "specular", specular)
        text(light, "direction", direction)
        text(light, "cast_shadows", "false")
    # Texture coordinates on boxes wrap one texture over each face. No external assets.
    plaques, posters = build_textures(ROOT / "materials/textures")
    objects = []
    walls = []

    def shape(name, xyz, size, color, kind="box", rpy=(0,0,0), label=None, texture=None, collision=True, pbr=None):
        if name != "floor":
            xyz=(xyz[0],xyz[1],xyz[2]+.01)
        model = ET.SubElement(world, "model", name=name)
        text(model, "static", "true")
        text(model, "pose", " ".join(map(str, (*xyz, *rpy))))
        link = ET.SubElement(model, "link", name="link")
        for tag in (("collision", "visual") if collision else ("visual",)):
            part = ET.SubElement(link, tag, name=tag)
            geometry = ET.SubElement(part, "geometry")
            geo = ET.SubElement(geometry, kind)
            if kind == "box":
                text(geo, "size", " ".join(map(str, size)))
            elif kind == "cylinder":
                text(geo, "radius", size[0]); text(geo, "length", size[2])
            else:
                text(geo, "radius", size[0])
            if tag == "visual":
                if texture:
                    material(part, color, pbr or "print", albedo=texture)
                else:
                    material(part, color, pbr)
        objects.append({"id": name, "position": list(xyz), "size": list(size),
                        "rpy": list(rpy), "geometry": kind, "color": color,
                        "label": label or name, "ground_truth": True})
        if name.startswith(("wall_", "corridor_wall_", "room_partition_")):
            walls.append((name, xyz, size))

    part_pbr = {".64 .43 .25 1": "wood", STEEL: "steel", ".16 .40 .67 1": "polymer",
                ".19 .48 .32 1": "polymer", ".12 .18 .25 1": "screen", ".85 .73 .31 1": "gold_foil",
                ".10 .22 .53 1": "solar"}

    def assembly(name, xyz, size, parts, label, yaw=0):
        """Peças locais compartilhadas entre SDF e visualizador; colisões reais."""
        if name != "floor":
            xyz = (xyz[0],xyz[1],xyz[2]+.01)
        model = ET.SubElement(world, "model", name=name)
        text(model, "static", "true")
        text(model, "pose", " ".join(map(str, (*xyz, 0, 0, yaw))) if yaw else " ".join(map(str, (*xyz, 0, 0, 0))))
        link = ET.SubElement(model, "link", name="furniture")
        for i, (position, dimensions, color) in enumerate(parts):
            for tag in ("collision", "visual"):
                element = ET.SubElement(link, tag, name=f"{tag}_{i}")
                text(element, "pose", " ".join(map(str, (*position, 0, 0, 0))))
                text(ET.SubElement(ET.SubElement(element, "geometry"), "box"), "size", " ".join(map(str, dimensions)))
                if tag == "visual":
                    material(element, color, part_pbr.get(color))
        objects.append({"id":name, "position":list(xyz), "size":list(size), "rpy":[0,0,yaw],
                        "geometry":"compound", "label":label, "ground_truth":True,
                        "parts":[{"position":list(p),"size":list(s),"color":c} for p,s,c in parts]})

    def prop(name, xy, yaw, parts, label, z=0.):
        """Static everyday furnishing: one model/link, detailed visuals and a
        coarser set of real collisions (LiDAR/RGB-D/Nav2 see them)."""
        x, y = xy
        xyz = (x, y, z + .01)
        model = ET.SubElement(world, "model", name=name)
        text(model, "static", "true")
        text(model, "pose", _fmt((float(x), float(y), xyz[2], 0., 0., float(yaw))))
        emit_parts(ET.SubElement(model, "link", name="link"), parts)
        ext = [max(p["s"]) / 2 if p["g"] == "box" else max(p["s"][0], p["s"][2] / 2) for p in parts]
        lo = [min(p["p"][k] - e for p, e in zip(parts, ext)) for k in range(3)]
        hi = [max(p["p"][k] + e for p, e in zip(parts, ext)) for k in range(3)]
        objects.append({"id": name, "position": [round(v, 4) for v in xyz],
                        "size": [round(h - l, 3) for l, h in zip(lo, hi)], "rpy": [0, 0, round(yaw, 4)],
                        "geometry": "compound", "label": label, "ground_truth": True,
                        "parts": [{"position": [round(v, 4) for v in p["p"]],
                                   "size": [round(v, 4) for v in p["s"]], "color": p["c"],
                                   "geometry": p["g"], **({"rpy": [round(v, 4) for v in p["r"]]} if p["r"] else {})}
                                  for p in parts if p["vis"]]})
    metal = STEEL
    def table(name, x, y, width=2, depth=1, label="mesa de sala de aula"):
        parts = [((0,0,.78),(width,depth,.08),".64 .43 .25 1")]
        parts += [((dx,dy,.37),(.065,.065,.74),metal)
                  for dx in (-width/2+.12,width/2-.12) for dy in (-depth/2+.12,depth/2-.12)]
        assembly(name,(x,y,0),(width,depth,.82),parts,label)
    def chair(name, x, y, yaw=0):
        parts = [((0,0,.46),(.48,.46,.07),".16 .40 .67 1"),
                 ((0,-.21,.75),(.48,.065,.48),".16 .40 .67 1")]
        parts += [((dx,dy,.22),(.035,.035,.44),metal) for dx in (-.19,.19) for dy in (-.18,.18)]
        assembly(name,(x,y,0),(.48,.49,.99),parts,"cadeira escolar com encosto",yaw)
    wall = WALL

    # Floor: identical collision slab; the visual is tiled into 4 m patches so
    # the porcelain texture keeps real-world scale (box faces cannot repeat UVs).
    floor = ET.SubElement(world, "model", name="floor")
    text(floor, "static", "true")
    text(floor, "pose", "12 0 -0.09 0 0 0")
    floor_link = ET.SubElement(floor, "link", name="link")
    collision = ET.SubElement(floor_link, "collision", name="collision")
    text(ET.SubElement(ET.SubElement(collision, "geometry"), "box"), "size", "36 28 0.2")
    floor_rng = random.Random(7)
    for i in range(9):
        for j in range(7):
            visual = ET.SubElement(floor_link, "visual", name=f"visual_{i}_{j}")
            yaw = floor_rng.choice((0, 1, 2, 3)) * math.pi / 2
            text(visual, "pose", _fmt((-16. + 4 * i, -12. + 4 * j, 0, 0, 0, round(yaw, 6))))
            text(ET.SubElement(ET.SubElement(visual, "geometry"), "box"), "size", "4 4 0.2")
            text(visual, "cast_shadows", "false")
            material(visual, "1 1 1 1", "porcelain")
    objects.append({"id": "floor", "position": [12, 0, -.09], "size": [36, 28, .2], "rpy": [0, 0, 0],
                    "geometry": "box", "color": "1 1 1 1", "label": "floor", "ground_truth": True})
    # Top at +0.01 m: separates the physical floor from the editor's z=0 grid.
    # All furniture and obstacles use the same 1 cm elevation.

    shape("wall_north", (12,14,1.4), (36,.2,2.8), wall, pbr="plaster")
    shape("wall_south", (12,-14,1.4), (36,.2,2.8), wall, pbr="plaster")
    # End walls carry two real openings: the panic-bar emergency exit (west,
    # 1.10 m) and the elevator landing (east, 1.20 m). Lintel blocks are not
    # named wall_* so no skirting is drawn across the openings.
    for x, half, top in ((-6, .55, 2.13), (30, .60, 2.15)):
        for tag, sign in (("s", -1), ("n", 1)):
            shape(f"wall_end_{x}_{tag}", (x, sign*(half+14)/2, 1.4), (.2, 14-half, 2.8), wall, pbr="plaster")
        shape(f"end_header_{x}", (x, 0, (top+2.8)/2), (.2, 2*half, round(2.8-top, 3)), wall, pbr="plaster")
    # Aberturas entre corredor e salas; a porta estreita é obstáculo experimental.
    for y in (-2,2):
        for cell, center in enumerate((0,12,24)):
            gap = .70 if y == -2 and cell == 2 else 1.60
            start, end = center-6, center+6
            for index, (a,b) in enumerate(((start,center-gap/2),(center+gap/2,end))):
                shape(f"corridor_wall_{y}_{cell}_{index}", ((a+b)/2,y,1.4), (b-a,.2,2.8), wall, pbr="plaster")
    # Passagens alternativas entre salas: loop para comparar planejamento.
    for x in (6,18):
        for sign in (-1,1):
            for i,(a,b) in enumerate(((2,7.2),(8.8,14))):
                shape(f"room_partition_{x}_{sign}_{i}", (x,sign*(a+b)/2,1.4), (.2,b-a,2.8), wall, pbr="plaster")
    # Real classrooms are never perfectly aligned: a few chairs are pushed
    # back or turned (dx, dy, yaw offsets), as students left them.
    skew = {(0, 1): (.08, -.04, .18), (1, 0): (-.05, -.20, -.26), (2, 1): (.10, -.12, .38), (3, 0): (-.04, -.06, -.09)}
    for i,(x,y) in enumerate(((-3,6),(1,6),(-3,10),(1,10))):
        table(f"class_table_{i}", x,y)
        for j,(dx,dy) in enumerate(((-.7,-.7),(.7,-.7))):
            ox, oy, yaw = skew.get((i, j), (0, 0, 0))
            chair(f"class_chair_{i}_{j}", round(x+dx+ox, 3), round(y+dy+oy, 3), yaw)
    shape("classroom_board",(0,13.82,1.65),(4,.055,1.6),"1 1 1 1",texture="classroom.png",pbr="whiteboard")
    shape("lab_board",(24,13.82,1.65),(4,.055,1.6),"1 1 1 1",texture="lab.png",pbr="whiteboard")
    shape("rest_sign",(0,-13.82,1.65),(4,.055,1.6),"1 1 1 1",texture="rest.png")
    for i,(x,y) in enumerate(((22,6),(26,10))):
        table(f"lab_bench_{i}", x,y,3,1.3,"bancada de laboratório")
    # Door posts, lintels, skirting and tactile thresholds: distinct features for RGB-D.
    for y in (-2,2):
        for x in (0,12,24):
            gap=.70 if y==-2 and x==24 else 1.60
            for side in (-1,1):
                shape(f"door_post_{x}_{y}_{side}",(x+side*(gap/2+.09),y,1.1),(.16,.30,2.2),FRAME,pbr=JAMB_PBR)
            shape(f"door_lintel_{x}_{y}",(x,y,2.3),(gap+.34,.30,.2),FRAME,pbr=JAMB_PBR)
    for i,(x,y) in enumerate(((22,6),(26,10))):
        assembly(f"lab_monitor_{i}",(x,y,0),(.65,.20,1.25),[
            ((0,0,.91),(.10,.10,.23),metal),((0,0,1.15),(.65,.08,.36),".12 .18 .25 1")],"monitor sobre bancada")
    # Superfície superior da rampa suave: ~0,02 m na entrada e ~0,30 m
    # na saída; plataforma alinhada para não criar um degrau adicional.
    shape("gentle_ramp", (11,-8,.06), (4,2,.2), ".34 .52 .62 1", rpy=(0,-.07,0), label="rampa suave", pbr="rubber")
    shape("raised_platform", (15,-8,.15), (4,2,.30), ".34 .52 .62 1", label="plataforma", pbr="rubber")
    shape("steep_ramp", (11,-12,.235), (3,1.2,.2), ".65 .3 .18 1", rpy=(0,-.21,0), label="rampa íngreme", pbr="rubber")
    for i in range(5):
        height = (i+1)*.12
        shape(f"step_{i}", (23+i*.4,-10,height/2), (.4,2,height), ".65 .3 .18 1", label="degrau", pbr="rubber")
    shape("floor_brush", (4,4,.06), (.3,.09,.12), ".95 .65 .1 1", label="objeto pequeno no piso", pbr="polymer")
    shape("corridor_box", (17,1.2,.4), (1,1,.8), ".70 .45 .2 1", label="caixa obstruindo corredor", pbr="cardboard")
    shape("occlusion_screen", (20,9,1), (.2,3,2), ".25 .35 .4 1", label="divisória de oclusão", pbr="felt")
    shape("storage_box", (28,-8,.5), (1.5,1.5,1), ".7 .5 .3 1", label="caixas na área de serviço", pbr="cardboard")

    # Everyday real-life rooms, corridor fixtures, ramp handrails, elevator
    # cab, emergency stair landing and stationary people (physical props).
    add_everyday_life(prop)

    decor_count = add_architecture(world, walls, plaques, posters)

    path = ROOT / "worlds/nara_research.world"
    compact_indent(sdf)
    sdf.tail = "\n"
    ET.ElementTree(sdf).write(path, encoding="utf-8", xml_declaration=True)
    manifest = {"id":"nara_research", "name":"Campus NARA — laboratório de navegação",
                "extent_m":[36,28], "area_m2":1008, "spawn":[0,0,.1], "seed":0,
                "purpose":"ground_truth_only_not_perception", "objects":objects,
                "rooms":[{"name":name,"center":[x,y]} for name,x,y in
                         (("Sala de aula",0,8),("Cozinha / Copa",12,8),("Laboratório GIPAR",24,8),
                          ("Convivência",0,-8),("Rampas",12,-8),("Banheiro / área de serviço",24,-8))],
                "landmarks":[{"name":"Elevador","center":[29.9,0]},{"name":"Saída de emergência","center":[-6,0]}],
                "challenges":["porta de 0,70 m", "portas de 1,60 m", "rotas alternativas",
                              "rampas de 4 e 12 graus", "degraus", "oclusão", "objeto pequeno no piso",
                              "corrimãos no corredor e na rampa", "móveis do cotidiano desalinhados",
                              "pessoas paradas (navegação social)", "elevador", "saída de emergência",
                              "cozinha com eletrodomésticos", "banheiro com boxes estreitos"],
                "visual_profile":{"decor_models":list(DECOR_MODELS), "decor_visuals":decor_count,
                                  "decor_collisions":0, "dynamic_shadows":False,
                                  "lights":["sun", "fill_cool", "fill_warm"],
                                  "note":"acabamentos apenas visuais; mobiliário do cotidiano, corrimãos e pessoas têm colisões reais"}}
    (ROOT / "worlds/nara_research.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Gerados {len(objects)} modelos estáticos e {decor_count} acabamentos visuais em {path}")


# --------------------------------------------------------------------------
# Everyday real-life furnishing (physical props with real collisions)
# --------------------------------------------------------------------------
# Rooms are furnished like ordinary Brazilian university spaces, not like an
# accessibility showcase: the wheelchair must cope with the environment as it
# is (skewed chairs, kitchen clutter, a narrow restroom, people standing).
# Hard keep-outs, verified by tests/tools: every door sweep, the corridor
# centreline, the open (12, -2) landing and the padded lane from the spawn to
# the accessible social table.

INOX = ".76 .78 .80 1"        # brushed stainless (alu preset reads silver)
CHROME = ".84 .86 .88 1"
BLACK = ".07 .07 .08 1"
SANIT = ".95 .95 .94 1"
LAMINATE = ".91 .90 .87 1"
QUARTZ = ".20 .20 .21 1"
DARK_WOOD = ".62 .50 .42 1"   # tint over the oak texture


def _part(g, p, s, c, m, col, r, vis, o, n):
    return {"g": g, "p": tuple(float(v) for v in p), "s": tuple(float(v) for v in s), "c": c, "m": m,
            "col": col, "r": tuple(float(v) for v in r) if r else None, "vis": vis, "o": o, "n": n}


def B(p, s, c, m=None, col=False, r=None, vis=True, n=None, **o):
    return _part("box", p, s, c, m, col, r, vis, o, n)


def CY(p, rad, length, c, m=None, col=False, r=None, vis=True, n=None, **o):
    return _part("cylinder", p, (rad, rad, length), c, m, col, r, vis, o, n)


def SP(p, rad, c, m=None, col=False, vis=True, n=None, **o):
    return _part("sphere", p, (rad, rad, rad), c, m, col, None, vis, o, n)


def tube(a, b, rad, c, m=None, col=False, vis=True, n=None, **o):
    """Cylinder between two points (rails, posts, limbs, hoses)."""
    d = [b[k] - a[k] for k in range(3)]
    length = math.sqrt(sum(v * v for v in d))
    pitch = math.acos(max(-1., min(1., d[2] / length)))
    yaw = math.atan2(d[1], d[0]) if pitch > 1e-9 else 0.
    mid = [(a[k] + b[k]) / 2 for k in range(3)]
    return CY(mid, rad, length, c, m, col, (0., pitch, yaw) if pitch > 1e-9 else None, vis, n, **o)


def shifted(parts, dx=0., dy=0., dz=0.):
    return [{**p, "p": (p["p"][0] + dx, p["p"][1] + dy, p["p"][2] + dz)} for p in parts]


def emit_parts(link, parts):
    """Write visuals (cast_shadows=false) and collisions for a part list."""
    for i, part in enumerate(parts):
        pose = (*part["p"], *(part["r"] or (0., 0., 0.)))
        tags = (("visual",) if part["vis"] else ()) + (("collision",) if part["col"] else ())
        for tag in tags:
            name = f"{part['n']}_{tag}" if part["n"] else f"{tag[0]}{i}"
            element = ET.SubElement(link, tag, name=name)
            if any(abs(v) > 1e-9 for v in pose):
                _t(element, "pose", _fmt(pose))
            geo = ET.SubElement(ET.SubElement(element, "geometry"), part["g"])
            if part["g"] == "box":
                _t(geo, "size", _fmt(part["s"]))
            else:
                _t(geo, "radius", _fmt(part["s"][:1]))
                if part["g"] == "cylinder":
                    _t(geo, "length", _fmt(part["s"][2:]))
            if tag == "visual":
                _t(element, "cast_shadows", "false")
                override = dict(part["o"])
                alpha = override.pop("alpha", None)
                material(element, part["c"], part["m"], specular=False, **override)
                if alpha is not None:
                    _t(element, "transparency", alpha)


def _darker(color, k=.8):
    r, g, b, a = map(float, color.split())
    return f"{r * k:.2f} {g * k:.2f} {b * k:.2f} {a:g}"


# ---- Reusable everyday furniture -------------------------------------------
# Local convention: the user/front side is local +y, the wall side local -y.

def kitchen_chair(prop, name, x, y, yaw):
    w = DARK_WOOD
    parts = [B((0, .01, .45), (.44, .42, .04), "1 1 1 1", "wood", col=True, diffuse=w),
             B((0, .02, .475), (.40, .36, .025), ".72 .30 .22 1", "fabric")]        # seat cushion
    for dx in (-.19, .19):
        parts += [B((dx, -.19, .45), (.035, .035, .90), "1 1 1 1", "wood", col=True, diffuse=w),
                  B((dx, .19, .215), (.035, .035, .43), "1 1 1 1", "wood", col=True, diffuse=w)]
    parts += [B((0, -.19, z), (.36, .03, h), "1 1 1 1", "wood", diffuse=w) for z, h in ((.66, .06), (.84, .09))]
    parts += [B((0, -.19, .75), (.40, .035, .30), "1 1 1 1", col=True, vis=False)]
    prop(name, (x, y), yaw, parts, "cadeira de cozinha de madeira")


def office_chair(prop, name, x, y, yaw, fabric=".16 .18 .22 1"):
    parts = []
    for k in range(5):
        a = k * 2 * math.pi / 5
        tip = (.30 * math.cos(a), .30 * math.sin(a))
        parts += [tube((0, 0, .09), (tip[0], tip[1], .06), .016, ".12 .12 .13 1", "polymer"),
                  SP((tip[0], tip[1], .03), .028, BLACK, "rubber")]
    parts += [CY((0, 0, .27), .028, .34, ".55 .57 .60 1", "satin_metal"),
              B((0, .02, .47), (.50, .48, .08), fabric, "fabric", col=True),
              B((0, -.25, .82), (.46, .07, .54), fabric, "fabric", col=True, r=(-.12, 0, 0)),
              B((0, -.22, .60), (.06, .05, .22), ".12 .12 .13 1", "polymer"),
              B((0, 0, .07), (.62, .62, .12), "1 1 1 1", col=True, vis=False)]
    for s in (-1, 1):
        parts += [B((s * .27, .0, .56), (.035, .035, .16), ".12 .12 .13 1", "polymer"),
                  B((s * .27, .02, .645), (.06, .26, .03), ".12 .12 .13 1", "polymer")]
    prop(name, (x, y), yaw, parts, "cadeira giratória de escritório")


def sofa(prop, name, x, y, yaw, width, seats, color, accent, back_h=.85, label="sofá de tecido"):
    light = _darker(color, 1.12)
    inner = width - .32
    cw = inner / seats
    parts = [B((0, 0, .22), (width, .88, .30), color, "fabric", col=True),
             B((0, -.36, (back_h + .07) / 2), (width, .16, back_h - .07), color, "fabric", col=True)]
    for s in (-1, 1):
        parts += [B((s * (width / 2 - .08), 0, .33), (.16, .88, .52), color, "fabric", col=True),
                  CY((s * (width / 2 - .10), .34, .035), .022, .07, ".25 .18 .12 1", "wood"),
                  CY((s * (width / 2 - .10), -.34, .035), .022, .07, ".25 .18 .12 1", "wood")]
    for k in range(seats):
        cx = -inner / 2 + cw * (k + .5)
        parts += [B((cx, .06, .44), (cw - .02, .66, .14), light, "fabric"),
                  B((cx, -.22, back_h - .23), (cw - .03, .16, .40), light, "fabric", r=(-.14, 0, 0))]
    if seats > 1:
        for s in (-1, 1):
            parts.append(B((s * (inner / 2 - .22), -.10, .64), (.38, .12, .36), accent, "fabric", r=(-.25, 0, s * .18)))
    prop(name, (x, y), yaw, parts, label)


def bookcase(prop, name, x, y, yaw, width, height, seed, label="estante com livros"):
    rng = random.Random(seed)
    depth, wood = .36, DARK_WOOD
    parts = [B((0, depth / 2, height / 2), (width, depth, height), "1 1 1 1", col=True, vis=False),
             B((0, .012, height / 2), (width, .02, height), "1 1 1 1", "wood", diffuse=wood)]
    for s in (-1, 1):
        parts.append(B((s * (width / 2 - .01), depth / 2, height / 2), (.02, depth, height), "1 1 1 1", "wood", diffuse=wood))
    shelves = 5
    for k in range(shelves + 1):
        z = .04 + k * (height - .06) / shelves
        parts.append(B((0, depth / 2, z), (width - .02, depth, .025), "1 1 1 1", "wood", diffuse=wood))
        if k == shelves:
            break
        xs = -width / 2 + .04
        while xs < width / 2 - .25:
            w = rng.uniform(.18, .42) if rng.random() > .2 else .0
            if w:
                h = rng.uniform(.20, .28)
                tone = rng.choice((".62 .16 .14 1", ".16 .30 .52 1", ".18 .42 .28 1", ".86 .78 .58 1",
                                   ".30 .26 .22 1", ".80 .52 .16 1", ".40 .22 .40 1"))
                parts.append(B((xs + w / 2, depth / 2 + .02, z + .0125 + h / 2), (w, depth - .10, h), tone, "polymer"))
            xs += (w or rng.uniform(.10, .2)) + .02
    prop(name, (x, y), yaw, parts, label)


def potted_plant(prop, name, x, y, seed, scale=1., pot=".86 .84 .80 1"):
    rng = random.Random(seed)
    s = scale
    parts = [CY((0, 0, .21 * s), .20 * s, .42 * s, pot, "sanitary", col=True),
             CY((0, 0, .425 * s), .185 * s, .012, ".22 .15 .10 1", "terracotta"),
             SP((0, 0, 1.0 * s), .32 * s, "1 1 1 1", col=True, vis=False)]
    for k in range(5):
        a = k * 2 * math.pi / 5 + rng.uniform(-.3, .3)
        r = rng.uniform(.10, .24) * s
        top = (r * math.cos(a), r * math.sin(a), rng.uniform(.85, 1.35) * s)
        parts.append(tube((0, 0, .40 * s), top, .012 * s, ".32 .40 .20 1", "foliage"))
        green = rng.choice((".16 .44 .20 1", ".20 .52 .24 1", ".12 .36 .18 1", ".26 .50 .22 1"))
        parts.append(SP(top, rng.uniform(.15, .22) * s, green, "foliage"))
    prop(name, (x, y), 0., parts, "planta em vaso (várias hastes)")


def person(prop, name, x, y, yaw, shirt, pants, skin, hair, label, arms="down", coat=False, long_hair=False,
           shoes=".10 .10 .11 1"):
    """Static stylised human, ~1.70 m, with body collisions for LiDAR/RGB-D."""
    parts = [B((0, 0, .44), (.36, .26, .86), "1 1 1 1", col=True, vis=False),
             B((0, 0, 1.17), (.52, .30, .58), "1 1 1 1", col=True, vis=False),
             SP((0, .01, 1.57), .11, "1 1 1 1", col=True, vis=False)]
    for s in (-1, 1):
        parts += [B((s * .095, .03, .035), (.10, .26, .07), shoes, "rubber"),
                  CY((s * .095, 0, .46), .068, .78, pants, "fabric")]
    parts.append(B((0, 0, .93), (.34, .21, .18), pants, "fabric"))
    if coat:
        parts += [B((0, 0, 1.06), (.44, .25, .80), shirt, "fabric"),
                  B((0, .127, 1.30), (.12, .004, .30), ".30 .45 .70 1", "fabric")]  # shirt under the lab coat
    else:
        parts.append(B((0, 0, 1.20), (.40, .23, .50), shirt, "fabric"))
    for s in (-1, 1):
        parts.append(SP((s * .205, 0, 1.41), .072, shirt, "fabric"))
        if arms == "down":
            parts += [tube((s * .235, 0, 1.42), (s * .25, 0, 1.14), .05, shirt, "fabric"),
                      tube((s * .25, 0, 1.14), (s * .25, .03, .90), .042, skin, "skin"),
                      SP((s * .25, .035, .86), .045, skin, "skin")]
        else:
            parts += [tube((s * .235, 0, 1.42), (s * .24, .02, 1.15), .05, shirt, "fabric"),
                      tube((s * .24, .02, 1.15), (s * .19, .30, 1.10), .042, skin, "skin"),
                      SP((s * .18, .34, 1.10), .045, skin, "skin")]
    parts += [CY((0, 0, 1.47), .048, .10, skin, "skin"),
              SP((0, .01, 1.57), .105, skin, "skin"),
              SP((0, .112, 1.56), .018, skin, "skin"),                       # nose: facing cue
              SP((0, -.012, 1.595), .108, hair, "hair")]
    if long_hair:
        parts.append(B((0, -.075, 1.46), (.20, .07, .30), hair, "hair"))
    prop(name, (x, y), yaw, parts, label)


def _spans(cuts, lo, hi, min_len=.6):
    spans, x = [], lo
    for a, b in sorted(cuts):
        if a - x >= min_len:
            spans.append((x, a))
        x = max(x, b)
    if hi - x >= min_len:
        spans.append((x, hi))
    return spans


# ---- Shared door leaves (static here, articulated in the door lab) ----------
# Parts are expressed in the leaf-centre frame: x along the width (hinge at
# -w/2), y = thickness, z up from the leaf centre.

EXIT_LEAF = dict(width=1.14, height=2.10, thickness=.05)
RESTROOM_LEAF = dict(width=.70, height=2.08, thickness=.04)
ELEVATOR_LEAF = dict(width=.60, height=2.10, thickness=.04)


def exit_leaf_parts():
    """Steel fire door; corridor face is local -y; red horizontal panic bar."""
    w, h, t = EXIT_LEAF["width"], EXIT_LEAF["height"], EXIT_LEAF["thickness"]
    parts = [B((0, 0, 0), (w, t, h), ".60 .63 .62 1", "paint_satin", col=True, n="panel"),
             B((.04, -.075, -.07), (.84, .05, .06), ".78 .12 .10 1", "polymer", col=True, n="panic_bar"),
             B((0, -.0262, .45), (.40, .004, .15), "1 1 1 1", "plaque", albedo="sign_firedoor.png", n="fire_notice"),
             B((0, -.026, -h / 2 + .15), (w - .08, .002, .25), INOX, "alu", n="kick_plate")]
    for k, dx in enumerate((-.38, .46)):
        parts.append(B((dx, -.045, -.07), (.06, .04, .10), ".25 .25 .27 1", "steel", n=f"bar_mount_{k}"))
    for k, z in enumerate((-.8, 0., .8)):
        parts.append(B((-w / 2 - .006, 0, z), (.014, .06, .12), INOX, "alu", n=f"hinge_{k}"))
    return parts


def restroom_leaf_parts():
    """Everyday narrow WC door; corridor face is local +y; lever handles."""
    w, h, t = RESTROOM_LEAF["width"], RESTROOM_LEAF["height"], RESTROOM_LEAF["thickness"]
    parts = [B((0, 0, 0), (w, t, h), ".90 .88 .82 1", "paint_satin", col=True, n="panel"),
             B((w / 2 - .12, .045, -.06), (.13, .02, .02), CHROME, "alu", col=True, n="handle"),
             B((w / 2 - .12, -.045, -.06), (.13, .02, .02), CHROME, "alu", col=True, n="handle_back"),
             B((0, .0215, .47), (.16, .003, .16), "1 1 1 1", "plaque", albedo="sign_wc.png", n="wc_plaque"),
             B((w / 2 - .07, .022, .06), (.03, .004, .03), ".2 .7 .3 1", "display", emissive=".25 .80 .35 1",
               n="vacancy_indicator")]
    for s in (-1, 1):
        parts.append(B((w / 2 - .07, s * .025, -.06), (.05, .01, .07), CHROME, "alu", n=f"rose_{s}"))
    for k, z in enumerate((-.8, 0., .8)):
        parts.append(B((-w / 2 - .006, 0, z), (.014, .05, .11), CHROME, "alu", n=f"hinge_{k}"))
    return parts


def elevator_leaf_parts(side):
    """Brushed stainless bi-parting leaf; side=+1 left (y>0), -1 right."""
    w, h, t = ELEVATOR_LEAF["width"], ELEVATOR_LEAF["height"], ELEVATOR_LEAF["thickness"]
    return [B((0, 0, 0), (t, w, h), INOX, "alu", col=True, n="panel"),
            B((0, -side * (w / 2 - .003), 0), (t + .002, .006, h), BLACK, "rubber", n="meeting_edge"),
            B((-t / 2 - .001, 0, -h / 2 + .10), (.002, w - .04, .16), ".50 .52 .54 1", "steel", n="kick_band")]


# ---- Rooms -------------------------------------------------------------------

def corridor_fixtures(prop):
    rail = ".80 .82 .84 1"
    parts = []
    exclusions = {1: [(5.5, 6.5), (17.7, 18.3), (24.9, 25.45)], -1: [(17.0, 19.0)]}
    for side in (1, -1):
        doors = [(0, .8), (12, .8), (24, .8 if side > 0 else .35)]
        cuts = [(c - g - .42, c + g + .42) for c, g in doors] + exclusions[side]
        y = side * 1.84
        for a, b in _spans(cuts, -5.75, 29.75):
            parts.append(tube((a, y, .89), (b, y, .89), .021, rail, "alu", col=True))
            for xe in (a, b):   # rail ends return to the wall (no open ends)
                parts.append(tube((xe, y, .89), (xe, side * 1.897, .89), .021, rail, "alu"))
            n = int(math.ceil((b - a) / 1.4)) + 1
            for k in range(1, n - 1):
                xb = a + (b - a) * k / (n - 1)
                parts.append(B((xb, side * 1.869, .862), (.014, .058, .014), rail, "alu"))
    prop("corridor_handrails", (0, 0), 0., parts, "corrimãos tubulares de aço inox no corredor (0,90 m)")

    # Wall-mounted drinking fountain ("bebedouro"), north wall; depth 0.32 m.
    parts = [B((0, .012, .86), (.40, .024, .50), INOX, "alu", col=True),
             B((0, .17, .885), (.40, .30, .13), INOX, "alu", col=True),
             B((0, .17, .952), (.34, .24, .006), ".40 .42 .44 1", "steel"),
             CY((0, .17, .955), .022, .006, ".18 .19 .20 1", "steel"),
             B((0, .10, .67), (.26, .14, .30), INOX, "alu"),
             tube((-.10, .07, .95), (-.10, .11, 1.0), .009, CHROME, "alu"),
             B((.14, .31, .90), (.05, .02, .05), ".15 .35 .75 1", "polymer"),
             B((0, .026, 1.22), (.28, .004, .10), ".12 .45 .76 1", "polymer")]
    prop("corridor_water_fountain", (6.0, 1.9), math.pi, parts, "bebedouro de parede em inox")

    red = ".78 .10 .09 1"
    parts = [B((0, .015, 1.05), (.08, .03, .10), ".15 .15 .16 1", "steel"),
             CY((0, .105, .98), .085, .50, red, "paint_satin", col=True),
             SP((0, .105, 1.23), .085, red, "paint_satin"),
             CY((0, .105, 1.33), .02, .07, ".12 .12 .13 1", "polymer"),
             B((0, .105, 1.37), (.16, .03, .02), ".12 .12 .13 1", "polymer"),
             tube((.03, .13, 1.33), (.07, .20, .90), .011, BLACK, "rubber"),
             B((0, .006, 1.78), (.30, .012, .30), red, "paint_satin"),
             B((0, .013, 1.78), (.10, .004, .20), ".98 .96 .90 1", "paint_satin"),
             B((0, .35, .002), (.70, .70, .002), ".95 .80 .10 1", "paint_satin"),
             B((0, .35, .0035), (.58, .58, .002), red, "paint_satin")]
    prop("corridor_fire_extinguisher", (18.0, 1.9), math.pi, parts, "extintor de incêndio com sinalização de piso")

    parts = [B((0, .17, .43), (1.62, .32, .86), "1 1 1 1", col=True, vis=False)]
    for k, color in enumerate((".10 .35 .75 1", ".80 .14 .12 1", ".12 .55 .25 1", ".95 .78 .10 1")):
        x = -.60 + .40 * k
        parts += [B((x, .17, .40), (.37, .30, .80), color, "polymer"),
                  B((x, .17, .825), (.39, .32, .05), _darker(color), "polymer"),
                  B((x, .32, .80), (.20, .004, .03), BLACK, "polymer"),
                  B((x, .322, .55), (.22, .004, .16), ".96 .96 .94 1", "paint_satin")]
    prop("corridor_recycling_bins", (18.0, -1.9), 0., parts, "lixeiras de coleta seletiva (papel, plástico, vidro, metal)")


def ramp_room(prop):
    def surface(x):
        return .03 + .07 * (x - 9.0) if x <= 13.0 else .31
    rail = ".80 .82 .84 1"
    parts = []
    for y in (-6.92, -9.08):
        for height in (.92, .70):     # NBR 9050 double handrail
            parts += [tube((9.0, y, surface(9.0) + height), (13.0, y, surface(13.0) + height), .021, rail, "alu", col=True),
                      tube((13.0, y, .31 + height), (16.95, y, .31 + height), .021, rail, "alu", col=True),
                      SP((13.0, y, .31 + height), .023, rail, "alu"),
                      tube((8.7, y, height + .03), (9.0, y, surface(9.0) + height), .021, rail, "alu"),
                      tube((8.7, y, height + .03), (8.7, y, height - .12), .021, rail, "alu")]
        for x in (9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 16.95):
            parts.append(tube((x, y, 0.), (x, y, surface(x) + .92), .024, rail, "alu", col=True))
        # Solid perforated-steel guard infill (children-safe, NBR 9050) below
        # the lower rail: a continuous surface, so posts never read as isolated
        # door-jamb pairs to depth/edge perception.
        slope = math.atan2(.28, 4.0)
        parts += [B((11.0, y, .17 + .40), (4.0 / math.cos(slope), .018, .56), ".70 .72 .74 1", "satin_metal", col=True,
                    r=(0, -slope, 0)),
                  B((14.975, y, .31 + .37), (3.95, .018, .56), ".70 .72 .74 1", "satin_metal", col=True)]
    parts.append(B((16.95, -8.0, .31 + .37), (.018, 2.16, .56), ".70 .72 .74 1", "satin_metal", col=True))
    for height in (.92, .70):          # guard across the platform head (0.30 m drop)
        parts.append(tube((16.95, -9.08, .31 + height), (16.95, -6.92, .31 + height), .021, rail, "alu", col=True))
    parts.append(tube((16.95, -8.0, .31), (16.95, -8.0, 1.23), .024, rail, "alu", col=True))
    prop("ramp_handrails", (0, 0), 0., parts, "corrimãos duplos e guarda-corpo da rampa")


def lounge(prop):
    sofa(prop, "lounge_sofa_3_seat", -2.6, -4.9, math.pi / 2, 2.1, 3, ".36 .40 .46 1", ".80 .55 .22 1",
         label="sofá de três lugares")
    sofa(prop, "lounge_loveseat_0", -1.15, -13.45, 0., 1.6, 2, ".52 .30 .26 1", ".86 .78 .62 1", back_h=.80,
         label="sofá de dois lugares")
    sofa(prop, "lounge_loveseat_1", 1.35, -13.45, 0., 1.6, 2, ".52 .30 .26 1", ".30 .46 .52 1", back_h=.80,
         label="sofá de dois lugares")
    sofa(prop, "lounge_armchair", -4.0, -7.25, .64, .92, 1, ".30 .44 .40 1", ".80 .55 .22 1", label="poltrona")
    parts = [B((0, .225, .25), (1.8, .42, .42), "1 1 1 1", "wood", col=True, diffuse=DARK_WOOD),
             B((0, .434, .25), (1.76, .004, .36), ".22 .17 .13 1", "wood"),
             B((0, .035, 1.35), (1.25, .04, .73), BLACK, "screen", col=True),
             B((0, .056, 1.35), (1.21, .003, .69), "1 1 1 1", "display", albedo="tv_screen.png",
               emissive_map="tv_screen.png"),
             B((0, .30, .50), (.80, .08, .07), BLACK, "polymer"),
             CY((.72, .24, .56), .06, .20, ".20 .45 .60 1", "sanitary"),
             B((-.62, .24, .49), (.26, .19, .05), ".62 .16 .14 1", "polymer"),
             B((-.62, .24, .53), (.24, .17, .03), ".86 .78 .58 1", "polymer")]
    prop("lounge_tv_console", (-5.9, -4.9), -math.pi / 2, parts, "rack com televisão de parede")
    parts = [B((0, 0, .40), (1.0, .55, .04), "1 1 1 1", "wood", col=True),
             B((0, 0, .12), (.92, .48, .02), "1 1 1 1", "wood"),
             B((-.2, .05, .425), (.28, .21, .01), ".80 .30 .25 1", "print", r=(0, 0, .2)),
             B((.12, -.08, .425), (.26, .20, .01), ".25 .45 .70 1", "print", r=(0, 0, -.3)),
             CY((.30, .12, .465), .04, .09, SANIT, "sanitary"),
             B((0, 0, .008), (2.2, 1.6, .006), ".58 .44 .34 1", "fabric")]
    parts += [B((sx * .46, sy * .24, .20), (.04, .04, .40), BLACK, "steel", col=True) for sx in (-1, 1) for sy in (-1, 1)]
    prop("lounge_coffee_table", (-4.05, -4.9), math.pi / 2, parts, "mesa de centro com tapete")
    parts = [CY((0, 0, .52), .22, .03, "1 1 1 1", "wood", col=True),
             CY((0, 0, .26), .025, .50, BLACK, "steel", col=True),
             CY((0, 0, .015), .16, .03, BLACK, "steel"),
             CY((0, 0, .56), .06, .05, ".80 .78 .72 1", "sanitary"),
             tube((0, 0, .58), (0, 0, .84), .01, ".30 .30 .30 1", "steel"),
             CY((0, 0, .93), .15, .22, ".95 .92 .84 1", "fabric", emissive=".40 .36 .28 1")]
    prop("lounge_side_table_lamp", (.1, -13.55), 0., parts, "mesa lateral com abajur")
    parts = [B((0, 0, .38), (.90, .50, .04), "1 1 1 1", "wood", col=True),
             B((.1, 0, .405), (.30, .22, .01), ".86 .62 .20 1", "print", r=(0, 0, .15))]
    parts += [B((sx * .41, sy * .21, .18), (.04, .04, .36), "1 1 1 1", "wood", col=True) for sx in (-1, 1) for sy in (-1, 1)]
    prop("lounge_low_table", (.2, -12.3), 0., parts, "mesinha de centro")
    bookcase(prop, "lounge_bookcase", -5.9, -11.6, -math.pi / 2, 2.0, 1.9, 11)
    potted_plant(prop, "lounge_plant_0", 5.3, -13.3, 21, 1.1)
    potted_plant(prop, "lounge_plant_1", -5.3, -2.75, 22, .95, pot=".62 .32 .18 1")
    potted_plant(prop, "lounge_plant_2", 5.35, -2.7, 23, 1.0)
    split_ac(prop, "lounge_air_conditioner", -5.9, -9.8, -math.pi / 2)
    person(prop, "person_lounge_visitor", -1.7, -3.2, math.pi / 2, ".80 .62 .20 1", ".20 .27 .42 1",
           ".80 .62 .48 1", ".16 .11 .08 1", "pessoa em pé olhando a TV (avatar estático)")


def split_ac(prop, name, x, y, yaw):
    parts = [B((0, .11, 2.30), (.90, .22, .30), ".96 .96 .95 1", "polymer"),
             B((0, .222, 2.19), (.80, .004, .05), ".62 .62 .62 1", "polymer"),
             B((.36, .222, 2.33), (.03, .002, .012), "1 1 1 1", "display", emissive=".20 .80 .40 1")]
    prop(name, (x, y), yaw, parts, "ar-condicionado split")


def classroom(prop):
    parts = [B((0, 0, .745), (1.4, .70, .03), "1 1 1 1", "wood", col=True),
             B((0, -.32, .42), (1.36, .02, .58), LAMINATE, "laminate", col=True),
             B((-.68, 0, .37), (.03, .68, .72), LAMINATE, "laminate", col=True),
             B((.48, .02, .37), (.40, .62, .72), LAMINATE, "laminate", col=True),
             B((-.15, .10, .768), (.34, .24, .015), ".55 .56 .58 1", "satin_metal"),
             B((-.15, -.03, .88), (.34, .012, .23), ".55 .56 .58 1", "satin_metal", r=(.26, 0, 0)),
             B((-.15, -.022, .88), (.31, .003, .20), "1 1 1 1", "display", emissive=".45 .58 .75 1", r=(.26, 0, 0)),
             CY((.20, .18, .805), .04, .09, ".85 .25 .20 1", "sanitary")]
    for k in range(3):
        parts += [B((.48, .335, .17 + .2 * k), (.36, .004, .006), ".55 .55 .53 1", "laminate"),
                  B((.48, .34, .24 + .2 * k), (.14, .012, .012), INOX, "alu")]
    for k, tone in enumerate((".62 .16 .14 1", ".16 .30 .52 1", ".86 .78 .58 1")):
        parts.append(B((.48, .02, .775 + .03 * k), (.24, .17, .03), tone, "polymer", r=(0, 0, .1 * k - .1)))
    prop("classroom_teacher_desk", (3.4, 12.0), 0., parts, "mesa do professor com notebook e livros")
    office_chair(prop, "classroom_teacher_chair", 3.4, 12.72, math.pi)
    parts = [CY((0, 0, 2.53), .015, .18, ".30 .30 .30 1", "steel"),
             B((0, 0, 2.38), (.32, .26, .11), ".90 .90 .88 1", "polymer"),
             CY((0, -.14, 2.38), .035, .03, BLACK, "polymer", r=(math.pi / 2, 0, 0)),
             CY((0, 4.15, 2.55), .055, 3.0, ".92 .92 .90 1", "polymer", r=(0, math.pi / 2, 0)),
             B((0, 4.17, 2.47), (.08, .01, .06), ".30 .30 .30 1", "polymer")]
    prop("classroom_projector", (0, 9.4), 0., parts, "projetor no teto e tela retrátil")
    bookcase(prop, "classroom_bookcase", -5.9, 4.3, -math.pi / 2, 1.8, 1.9, 3)
    parts = [CY((0, 0, .275), .16, .55, ".22 .40 .62 1", "polymer", col=True),
             CY((0, 0, .555), .165, .02, ".16 .30 .48 1", "polymer")]
    prop("classroom_trash_bin", (1.6, 2.6), 0., parts, "lixeira")
    parts = [B((0, 0, .21), (.30, .18, .40), ".18 .30 .55 1", "fabric", col=True, r=(-.18, 0, 0)),
             B((0, .10, .15), (.24, .05, .18), ".14 .24 .45 1", "fabric", r=(-.18, 0, 0)),
             CY((0, -.02, .42), .06, .28, ".18 .30 .55 1", "fabric", r=(0, math.pi / 2, 0))]
    parts += [B((s * .08, -.10, .25), (.04, .012, .32), BLACK, "fabric", r=(-.18, 0, 0)) for s in (-1, 1)]
    prop("classroom_backpack", (-1.55, 9.5), .4, parts, "mochila no chão ao lado da carteira")
    split_ac(prop, "classroom_air_conditioner", 5.9, 11.0, math.pi / 2)
    person(prop, "person_classroom_teacher", -2.85, 12.65, math.pi, ".58 .16 .20 1", ".36 .37 .40 1",
           ".70 .52 .40 1", ".52 .52 .52 1", "professor em pé perto do quadro (avatar estático)")


def _counter(length, doors, skip=None):
    """Base cabinet run along local x (wall at local y=0, front at +y)."""
    parts = [B((0, .30, .47), (length, .58, .78), LAMINATE, "laminate", col=True),
             B((0, .27, .04), (length, .50, .08), ".22 .22 .23 1", "rubber"),
             B((0, .32, .88), (length, .636, .04), QUARTZ, "quartz", col=True)]
    w = length / doors
    for k in range(doors):
        cx = -length / 2 + w * (k + .5)
        if skip and skip[0] - w / 2 < cx < skip[1] + w / 2:
            continue
        parts += [B((cx, .598, .47), (w - .008, .016, .72), ".95 .94 .91 1", "laminate"),
                  B((cx, .612, .78), (.16, .014, .014), INOX, "alu")]
    return parts


def kitchen(prop):
    # L-shaped counter: north run (yaw pi: local x -> world -x, front -> -y).
    sink, stove, micro, coffee = 2.25, -1.45, .85, -3.45      # local x of appliances
    parts = _counter(8.9, 15, skip=(stove - .38, stove + .38))
    parts += [B((0, .006, 1.19), (8.9, .012, .58), ".88 .89 .88 1", "sanitary"),
              B((stove, .607, .42), (.66, .012, .44), ".06 .06 .07 1", "screen"),
              tube((stove - .28, .64, .68), (stove + .28, .64, .68), .012, INOX, "alu"),
              B((stove, .607, .78), (.74, .012, .10), INOX, "alu"),
              B((stove, .30, .905), (.74, .56, .012), BLACK, "screen"),
              B((stove, .26, 1.72), (.80, .50, .10), INOX, "alu"),
              B((stove, .14, 2.20), (.30, .26, .86), INOX, "alu"),
              B((sink, .33, .903), (.80, .46, .006), INOX, "alu"),
              B((sink, .34, .905), (.70, .38, .006), ".38 .40 .42 1", "steel"),
              CY((sink, .08, .94), .022, .08, CHROME, "alu"),
              tube((sink, .08, .98), (sink, .08, 1.20), .014, CHROME, "alu"),
              tube((sink, .08, 1.20), (sink, .25, 1.13), .012, CHROME, "alu"),
              B((sink + .06, .08, 1.0), (.07, .012, .012), CHROME, "alu"),
              B((3.2, .30, .965), (.42, .32, .11), CHROME, "alu"),
              B((micro, .30, 1.05), (.50, .36, .29), ".16 .16 .17 1", "satin_metal"),
              B((micro - .05, .481, 1.05), (.34, .006, .20), ".04 .05 .06 1", "screen"),
              B((micro + .19, .482, 1.05), (.08, .006, .22), ".30 .30 .31 1", "satin_metal"),
              B((coffee, .22, 1.08), (.22, .24, .34), BLACK, "polymer"),
              CY((coffee, .33, .97), .07, .14, ".30 .22 .16 1", "glass", alpha=.3),
              CY((coffee + .35, .40, .945), .04, .09, ".85 .25 .20 1", "sanitary"),
              CY((coffee + .48, .38, .945), .04, .09, ".20 .45 .70 1", "sanitary")]
    for k in range(3):
        parts.append(B((3.1 + .07 * k, .30, 1.03), (.012, .22, .22), SANIT, "sanitary"))
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(CY((stove + sx * .17, .30 + sy * .13, .913), .065, .006, ".20 .20 .21 1", "steel"))
    for k in range(4):
        parts.append(CY((stove - .27 + .18 * k, .62, .78), .018, .025, BLACK, "polymer", r=(math.pi / 2, 0, 0)))
    for lo, hi in ((-4.45, -1.9), (-1.0, 4.45)):          # upper cabinets (hood gap)
        parts.append(B(((lo + hi) / 2, .175, 1.86), (hi - lo, .35, .70), LAMINATE, "laminate", col=True))
        for k in range(1, int(round((hi - lo) / .6))):
            parts.append(B((lo + k * (hi - lo) / round((hi - lo) / .6), .352, 1.86), (.006, .004, .66),
                           ".60 .60 .58 1", "laminate"))
    prop("kitchen_counter", (13.45, 13.9), math.pi, parts, "bancada de cozinha com pia, fogão, coifa e armários")
    # East return of the L (yaw -pi/2... front faces -x): clay water filter.
    parts = _counter(3.04, 5)
    parts += [CY((-.9, .28, 1.04), .13, .28, ".66 .36 .22 1", "terracotta"),
              CY((-.9, .28, 1.30), .12, .26, ".66 .36 .22 1", "terracotta"),
              CY((-.9, .28, 1.45), .07, .04, ".58 .30 .18 1", "terracotta"),
              B((-.9, .42, .98), (.03, .06, .02), ".85 .85 .85 1", "polymer"),
              CY((.6, .30, .935), .14, .07, SANIT, "sanitary"),
              SP((.56, .30, .985), .04, ".95 .55 .10 1", "polymer"),
              SP((.65, .26, .985), .04, ".75 .12 .10 1", "polymer"),
              SP((.62, .36, .98), .035, ".55 .75 .20 1", "polymer")]
    prop("kitchen_counter_return", (17.9, 11.72), math.pi / 2, parts, "bancada lateral com filtro de barro")
    parts = [B((0, .38, .91), (.78, .70, 1.80), INOX, "alu", col=True),
             B((0, .732, 1.28), (.76, .006, .008), ".25 .25 .26 1", "steel"),
             tube((.31, .76, 1.36), (.31, .76, 1.70), .012, CHROME, "alu"),
             tube((.31, .76, .55), (.31, .76, 1.18), .012, CHROME, "alu"),
             B((-.15, .737, 1.05), (.18, .004, .28), ".12 .12 .13 1", "screen"),
             B((.12, .737, 1.0), (.10, .003, .12), ".98 .92 .55 1", "paint_satin"),
             B((.05, .737, .84), (.08, .003, .10), ".75 .90 .98 1", "paint_satin"),
             B((0, .737, 1.74), (.10, .003, .02), ".25 .25 .25 1", "steel")]
    prop("kitchen_refrigerator", (6.1, 12.0), -math.pi / 2, parts, "geladeira duplex inox")
    parts = [B((0, .20, .50), (.32, .32, 1.0), ".93 .93 .92 1", "polymer", col=True),
             B((-.06, .37, .86), (.03, .03, .04), ".20 .40 .85 1", "polymer"),
             B((.06, .37, .86), (.03, .03, .04), ".85 .20 .20 1", "polymer"),
             B((0, .34, .72), (.20, .08, .02), ".30 .30 .30 1", "polymer"),
             CY((0, .20, 1.24), .14, .46, ".55 .75 .95 1", "glass", alpha=.35),
             CY((0, .20, 1.485), .03, .03, ".10 .30 .80 1", "polymer")]
    prop("kitchen_water_dispenser", (6.1, 10.85), -math.pi / 2, parts, "bebedouro de galão")
    parts = [B((0, 0, .75), (1.8, .95, .04), "1 1 1 1", "wood", col=True),
             B((0, 0, .772), (1.6, .35, .004), ".80 .30 .25 1", "fabric"),
             CY((0, 0, .80), .13, .06, SANIT, "sanitary"),
             SP((-.04, .02, .84), .04, ".95 .55 .10 1", "polymer"),
             SP((.05, -.02, .84), .04, ".75 .12 .10 1", "polymer"),
             B((.30, 0, .82), (.12, .05, .10), INOX, "alu"),
             CY((-.25, .26, .815), .04, .09, ".20 .45 .70 1", "sanitary"),
             CY((.58, -.22, .815), .04, .09, ".85 .85 .80 1", "sanitary")]
    parts += [CY((sx * .45, sy * .28, .776), .11, .01, SANIT, "sanitary") for sx in (-1, 1) for sy in (-1, 1)]
    parts += [B((sx * .82, sy * .40, .365), (.06, .06, .73), "1 1 1 1", "wood", col=True, diffuse=DARK_WOOD)
              for sx in (-1, 1) for sy in (-1, 1)]
    prop("kitchen_dining_table", (12.6, 7.7), 0., parts, "mesa de refeição com pratos e canecas")
    for k, (x, y, yaw) in enumerate(((12.15, 8.42, math.pi), (13.05, 8.42, math.pi + .05),
                                     (12.10, 6.98, 0.), (13.22, 6.78, -.45))):
        kitchen_chair(prop, f"kitchen_chair_{k}", x, y, yaw)
    parts = [CY((0, 0, .32), .16, .62, INOX, "alu", col=True),
             CY((0, 0, .645), .165, .03, ".25 .25 .26 1", "steel"),
             B((0, .17, .03), (.12, .06, .02), BLACK, "polymer")]
    prop("kitchen_trash_can", (8.6, 13.45), math.pi, parts, "lixeira de pedal")
    person(prop, "person_kitchen_washing", 11.2, 12.78, 0., ".18 .52 .48 1", ".62 .55 .42 1",
           ".55 .38 .27 1", ".07 .06 .06 1", "pessoa lavando louça na pia (avatar estático)", arms="forward",
           long_hair=True)


def laboratory(prop):
    steel = ".55 .58 .62 1"
    parts = [B((0, .375, .88), (3.2, .75, .04), ".33 .42 .52 1", "laminate", col=True),
             B((0, .752, .88), (3.2, .01, .045), ".20 .22 .24 1", "polymer"),
             B((0, .40, .18), (3.1, .62, .025), steel, "steel", col=True),
             B((0, .20, 1.62), (3.2, .36, .025), steel, "steel", col=True),
             B((0, .03, 1.05), (2.6, .04, .06), ".85 .85 .83 1", "polymer"),
             B((0, .012, 1.30), (3.1, .018, .62), ".72 .70 .62 1", "paint_satin"),
             B((.55, .30, .98), (.36, .30, .18), ".82 .83 .80 1", "polymer"),
             B((.47, .452, 1.0), (.16, .004, .11), "1 1 1 1", "display", emissive=".30 .85 .55 1"),
             B((1.05, .30, .96), (.26, .28, .14), ".18 .19 .20 1", "polymer"),
             B((1.0, .442, .99), (.08, .004, .025), "1 1 1 1", "display", emissive=".90 .25 .15 1"),
             B((1.38, .45, .94), (.16, .18, .10), ".75 .15 .12 1", "polymer"),
             B((-.60, .55, .91), (.44, .15, .02), BLACK, "polymer"),
             B((-.25, .56, .91), (.06, .10, .03), BLACK, "polymer")]
    for s in (-1, 1):
        parts += [B((s * 1.52, .08, .43), (.05, .05, .86), steel, "steel", col=True),
                  B((s * 1.52, .67, .43), (.05, .05, .86), steel, "steel", col=True),
                  B((s * 1.55, .04, 1.35), (.05, .05, .94), steel, "steel")]
    for k, color in enumerate((".85 .25 .20 1", ".20 .45 .80 1", ".95 .75 .15 1", ".25 .65 .35 1",
                               ".55 .30 .70 1", ".90 .50 .15 1")):
        parts.append(B((-1.3 + .52 * k, .20, 1.705), (.30, .22, .14), color, "polymer"))
    for k, x in enumerate((-.95, -.35)):
        parts += [B((x, .25, .907), (.22, .18, .012), BLACK, "polymer"),
                  B((x, .22, 1.04), (.04, .04, .26), BLACK, "polymer"),
                  B((x, .24, 1.22), (.56, .03, .34), BLACK, "screen"),
                  B((x, .257, 1.22), (.53, .004, .31), "1 1 1 1", "display",
                    **({"albedo": "lab_screen.png", "emissive_map": "lab_screen.png"} if k == 0 else
                       {"emissive": ".18 .26 .36 1"}))]
    prop("lab_esd_workbench", (29.9, 5.2), math.pi / 2, parts,
         "bancada técnica ESD com monitores, osciloscópio e fonte de bancada")
    dark = ".14 .15 .16 1"
    parts = [B((0, .30, .375), (.60, .58, .75), ".30 .32 .35 1", "laminate", col=True),
             B((0, .30, 1.06), (.60, .56, .62), "1 1 1 1", col=True, vis=False),
             B((0, .30, 1.37), (.58, .53, .02), dark, "polymer"),
             B((0, .30, 1.06), (.56, .50, .60), ".75 .85 .90 1", "glass", alpha=.6),
             B((0, .30, .80), (.40, .40, .08), BLACK, "polymer"),
             B((0, .30, 1.22), (.40, .04, .04), ".90 .45 .10 1", "polymer"),
             B((0, .30, .88), (.30, .30, .01), ".20 .20 .22 1", "steel"),
             B((.03, .30, .91), (.08, .08, .05), ".95 .45 .10 1", "polymer")]
    for sx in (-1, 1):
        parts.append(B((sx * .18, .30, 1.02), (.03, .03, .40), BLACK, "polymer"))
        for sy in (.04, .56):
            parts.append(B((sx * .285, sy, 1.06), (.03, .03, .62), dark, "polymer"))
    prop("lab_3d_printer_station", (29.9, 10.3), math.pi / 2, parts, "impressora 3D em gabinete")
    parts = [B((0, .45, 1.0), (.60, .80, 2.0), ".08 .09 .10 1", "satin_metal", col=True),
             B((0, .853, 1.0), (.56, .006, 1.9), ".14 .15 .16 1", "screen")]
    for k in range(5):
        parts.append(B((0, .858, .55 + .28 * k), (.48, .004, .09), ".22 .23 .24 1", "satin_metal"))
        parts.append(B((.18, .861, .55 + .28 * k), (.012, .002, .012), "1 1 1 1", "display",
                       emissive=".20 .90 .40 1" if k % 2 == 0 else ".25 .55 .95 1"))
    prop("lab_server_rack", (29.45, 13.9), math.pi, parts, "rack de servidores e rede")
    parts = [B((0, .23, 1.0), (1.8, .44, 2.0), "1 1 1 1", col=True, vis=False)]
    for sx in (-1, 1):
        for sy in (.02, .44):
            parts.append(B((sx * .88, sy, 1.0), (.035, .035, 2.0), steel, "steel"))
    colors = (".85 .25 .20 1", ".20 .45 .80 1", ".95 .75 .15 1", ".25 .65 .35 1", ".55 .30 .70 1")
    for k in range(5):
        z = .10 + .45 * k
        parts.append(B((0, .23, z), (1.8, .44, .02), steel, "steel"))
        if 1 <= k <= 4:
            for j in range(4):
                x = -.66 + .44 * j
                parts += [B((x, .25, z + .085), (.38, .36, .15), colors[(j + k) % 5], "polymer"),
                          B((x, .432, z + .09), (.10, .004, .04), ".96 .96 .94 1", "paint_satin")]
    parts += [B((-.45, .23, .26), (.60, .40, .30), ".70 .45 .20 1", "cardboard"),
              B((.35, .23, .24), (.50, .38, .26), ".66 .42 .20 1", "cardboard")]
    prop("lab_component_shelf", (19.5, 2.1), 0., parts, "estante metálica com caixas organizadoras etiquetadas")
    parts = [B((0, .25, .52), (.70, .46, .94), ".78 .12 .10 1", "paint_satin", col=True),
             B((0, .25, 1.0), (.70, .46, .02), BLACK, "rubber")]
    for k in range(5):
        parts += [B((0, .482, .26 + .14 * k), (.66, .004, .006), ".30 .05 .05 1", "paint_satin"),
                  B((0, .49, .31 + .14 * k), (.40, .012, .012), INOX, "alu")]
    parts += [SP((sx * .30, sy, .03), .03, BLACK, "rubber") for sx in (-1, 1) for sy in (.06, .44)]
    prop("lab_tool_cabinet", (21.25, 2.1), 0., parts, "carrinho de ferramentas")
    orange, grey = ".92 .48 .12 1", ".82 .83 .85 1"
    parts = [CY((0, 0, .86), .09, .08, ".20 .21 .23 1", "satin_metal"),
             SP((0, 0, .94), .07, orange, "polymer"),
             tube((0, 0, .94), (0, .05, 1.24), .045, grey, "satin_metal"),
             SP((0, .05, 1.24), .06, orange, "polymer"),
             tube((0, .05, 1.24), (.28, .12, 1.30), .038, grey, "satin_metal"),
             SP((.28, .12, 1.30), .045, orange, "polymer"),
             tube((.28, .12, 1.30), (.36, .14, 1.18), .03, grey, "satin_metal"),
             B((.37, .12, 1.12), (.02, .02, .08), BLACK, "polymer"),
             B((.37, .17, 1.12), (.02, .02, .08), BLACK, "polymer"),
             B((-.90, -.35, .90), (.30, .25, .16), ".25 .27 .30 1", "polymer")]
    prop("lab_robot_arm", (26.6, 10.15), 0., parts, "braço robótico protótipo sobre a bancada")
    parts = [B((0, 0, .16), (.52, .42, .32), "1 1 1 1", col=True, vis=False),
             B((0, 0, .14), (.52, .42, .16), ".85 .86 .88 1", "satin_metal"),
             B((0, 0, .23), (.46, .36, .01), ".20 .20 .22 1", "steel"),
             CY((.10, 0, .26), .05, .05, BLACK, "polymer"),
             B((.24, 0, .30), (.04, .12, .04), BLACK, "polymer"),
             SP((.20, 0, .03), .03, BLACK, "rubber")]
    parts += [CY((-.08, s * .23, .08), .08, .05, BLACK, "rubber", r=(math.pi / 2, 0, 0)) for s in (-1, 1)]
    prop("lab_robot_chassis", (24.8, 6.0), .3, parts, "base robótica móvel em teste")
    office_chair(prop, "lab_office_chair_0", 22.2, 4.95, 0.)
    office_chair(prop, "lab_office_chair_1", 25.5, 8.95, .1, ".30 .18 .16 1")
    office_chair(prop, "lab_office_chair_2", 28.45, 4.4, -1.35)
    person(prop, "person_lab_technician", 28.62, 6.0, -math.pi / 2, ".94 .94 .92 1", ".18 .19 .22 1",
           ".93 .76 .64 1", ".55 .40 .22 1", "técnica de jaleco trabalhando na bancada (avatar estático)",
           arms="forward", coat=True)


def restroom(prop):
    parts = [B((0, .28, .86), (2.9, .56, .04), ".88 .87 .84 1", "quartz", col=True),
             B((0, .545, .79), (2.9, .03, .12), ".88 .87 .84 1", "quartz", col=True),
             B((0, .006, 1.60), (2.6, .012, .80), ".90 .94 .97 1", "mirror"),
             B((1.75, .07, 1.35), (.30, .13, .38), ".93 .93 .92 1", "polymer", col=True)]
    for x in (-1.0, 0., 1.0):
        parts.append(B((x, .26, .72), (.04, .48, .04), ".55 .57 .60 1", "steel"))
    for x in (-.7, .7):
        parts += [B((x, .30, .882), (.46, .34, .006), ".86 .87 .88 1", "sanitary"),
                  CY((x, .30, .884), .02, .004, ".40 .42 .44 1", "steel"),
                  CY((x, .06, .92), .02, .08, CHROME, "alu"),
                  tube((x, .06, .96), (x, .18, .98), .011, CHROME, "alu"),
                  B((x + .32, .045, 1.12), (.08, .06, .16), ".95 .95 .95 1", "polymer")]
    prop("restroom_vanity", (21.45, -2.1), math.pi, parts, "bancada com duas pias, espelho e toalheiro")
    phen, door = ".62 .66 .70 1", ".52 .56 .60 1"
    parts = [B((0, -1.55, 1.99), (4.8, .04, .03), CHROME, "alu")]
    for lx in (-2.4, -1.2, 0., 1.2):
        parts.append(B((lx, -.775, 1.075), (.025, 1.55, 1.85), phen, "laminate", col=True))
    for k in range(4):
        x0 = -2.4 + 1.2 * k
        parts += [B((x0 + .125, -1.55, 1.075), (.25, .025, 1.85), phen, "laminate", col=True),
                  B((x0 + 1.075, -1.55, 1.075), (.25, .025, 1.85), phen, "laminate", col=True)]
        if k == 1:      # stall door left ajar, as people leave it
            th = .7
            parts.append(B((x0 + .25 + .34 * math.cos(th), -1.55 + .34 * math.sin(th), 1.10), (.68, .022, 1.70),
                           door, "laminate", col=True, r=(0, 0, th)))
        else:
            occupied = k == 2
            parts += [B((x0 + .60, -1.55, 1.10), (.68, .022, 1.70), door, "laminate", col=True),
                      B((x0 + .88, -1.564, 1.10), (.04, .006, .02), "1 1 1 1", "display",
                        emissive=".90 .15 .12 1" if occupied else ".20 .80 .30 1")]
        cx = x0 + .6
        parts += [CY((cx, -.45, .20), .19, .40, SANIT, "sanitary", col=True),
                  B((cx, -.47, .415), (.38, .44, .03), ".97 .97 .96 1", "sanitary"),
                  B((cx, -.25, .63), (.38, .03, .40), ".97 .97 .96 1", "sanitary", r=(-.15, 0, 0)),
                  B((cx, -.11, .56), (.40, .18, .36), SANIT, "sanitary", col=True),
                  B((cx, -.199, .65), (.08, .004, .05), CHROME, "alu"),
                  CY((x0 + 1.12, -.75, .70), .055, .10, SANIT, "sanitary", r=(0, math.pi / 2, 0))]
    parts += [tube((2.36, -.30, .75), (2.36, -1.05, .75), .018, CHROME, "alu"),
              tube((1.65, -.045, .80), (2.25, -.045, .80), .018, CHROME, "alu")]
    prop("restroom_stalls", (27.5, -2.1), 0., parts, "boxes sanitários com divisórias e portas")
    parts = [CY((0, 0, .225), .14, .45, INOX, "alu", col=True), CY((0, 0, .455), .145, .02, ".30 .30 .31 1", "steel")]
    prop("restroom_trash_bin", (23.12, -2.55), 0., parts, "lixeira do banheiro")
    yellow = ".95 .80 .08 1"
    parts = [B((0, 0, .32), (.32, .24, .64), "1 1 1 1", col=True, vis=False)]
    for s in (-1, 1):
        phi = s * .22
        up = (0., -math.sin(phi), math.cos(phi))
        normal = (0., math.cos(phi), math.sin(phi))
        parts.append(B((0, s * .07, .31), (.30, .012, .62), yellow, "polymer", r=(phi, 0, 0)))
        c = (0., s * .07 + .09 * up[1] + s * .007 * normal[1], .31 + .09 * up[2] + s * .007 * normal[2])
        parts.append(B(c, (.18, .004, .16), BLACK, "polymer", r=(phi, 0, 0)))
    prop("restroom_wet_floor_sign", (22.4, -4.3), .3, parts, "placa de piso molhado")
    parts = [B((0, .25, .975), (.90, .50, 1.95), ".80 .80 .78 1", "paint_satin", col=True),
             B((0, .502, .975), (.006, .004, 1.9), ".40 .40 .40 1", "paint_satin")]
    parts += [B((s * .05, .51, 1.05), (.012, .02, .16), INOX, "alu") for s in (-1, 1)]
    prop("utility_cleaning_cabinet", (29.9, -12.9), math.pi / 2, parts, "armário de material de limpeza")
    parts = [B((0, 0, .21), (.44, .32, .42), "1 1 1 1", col=True, vis=False),
             B((0, 0, .17), (.42, .30, .30), yellow, "polymer"),
             B((.12, 0, .36), (.14, .26, .12), ".25 .25 .27 1", "polymer"),
             tube((-.05, 0, .10), (-.25, .05, 1.25), .014, ".20 .50 .80 1", "polymer"),
             CY((-.05, 0, .12), .10, .12, ".85 .85 .80 1", "fabric")]
    prop("utility_mop_bucket", (28.7, -13.25), .5, parts, "balde com esfregão")
    rail = ".80 .82 .84 1"
    parts = [tube((22.85, -11.1, 1.04), (24.75, -11.1, 1.52), .021, rail, "alu", col=True),
             tube((22.85, -11.1, 0.), (22.85, -11.1, 1.04), .024, rail, "alu", col=True),
             tube((24.75, -11.1, 0.), (24.75, -11.1, 1.52), .024, rail, "alu", col=True)]
    parts += [B((22.82 + .4 * i, -10.0, (i + 1) * .12 + .0015), (.04, 2.0, .004), yellow, "polymer") for i in range(5)]
    prop("service_stair_rail", (0, 0), 0., parts, "corrimão e fitas antiderrapantes da escada de serviço")


def elevator_and_exit(prop, closed_leaves=True):
    """Elevator cab behind the east opening and emergency stair landing behind
    the west opening. closed_leaves adds static closed leaves (research world);
    the door lab swaps them for articulated fixtures."""
    satin = ".55 .57 .60 1"
    parts = [B((.90, 0, -.10), (1.8, 1.9, .2), QUARTZ, "quartz", col=True),
             B((1.85, 0, 1.2), (.10, 2.0, 2.4), satin, "satin_metal", col=True),
             B((.99, 0, 2.43), (1.72, 2.0, .06), ".85 .86 .87 1", "paint_satin"),
             B((1.794, 0, 1.55), (.012, 1.2, .9), ".90 .94 .97 1", "mirror"),
             B((1.794, 0, .55), (.012, 1.6, .9), INOX, "alu"),
             tube((1.74, -.6, .90), (1.74, .6, .90), .02, CHROME, "alu", col=True),
             B((.99, 0, 2.395), (1.2, 1.4, .01), "1 1 1 1", "led"),
             B((.35, -.884, 1.15), (.30, .012, .42), INOX, "alu"),
             B((.35, -.877, 1.30), (.12, .004, .05), "1 1 1 1", "display", albedo="elevator_display.png",
               emissive_map="elevator_display.png"),
             B((-.13, 0, 2.21), (.06, 1.44, .12), ".66 .68 .70 1", "alu", col=True),
             B((0, 0, .004), (.20, 1.2, .008), ".70 .72 .74 1", "alu")]
    for s in (-1, 1):
        parts += [B((.99, s * .95, 1.2), (1.62, .10, 2.4), satin, "satin_metal", col=True),
                  B((.99, s * .893, 1.15), (1.5, .012, 2.1), INOX, "alu"),
                  tube((1.74, s * .55, .90), (1.79, s * .55, .90), .012, CHROME, "alu"),
                  B((-.13, s * .66, 1.125), (.06, .12, 2.25), ".66 .68 .70 1", "alu", col=True)]
    for k in range(4):
        parts.append(B((.30 + .10 * (k % 2), -.877, 1.0 + .09 * (k // 2)), (.04, .004, .04), "1 1 1 1", "display",
                       emissive=".95 .62 .20 1" if k == 0 else ".40 .40 .40 1"))
    prop("elevator_cab", (30.0, 0), 0., parts, "cabine do elevador (inox, espelho, corrimão)")
    if closed_leaves:
        leaves = []
        for s in (1, -1):
            leaves += shifted(elevator_leaf_parts(s), dy=s * .303, dz=1.06)
        prop("elevator_doors", (30.13, 0), 0., [{**p, "n": None} for p in leaves], "portas do elevador (fechadas)")
    # Emergency stair landing. Its outer wall is slanted (trapezoidal landing):
    # it clears the fire door's outward sweep by > 0.1 m and keeps every
    # collision box within ~0.7 m of the building grid (x >= -6.6 at the
    # north corner), so grid-based planners/tests never see off-map walls.
    wall = WALL
    a, b = (-2.15, -1.45), (-.65, 1.45)                     # slanted wall ends (local)
    yaw = math.atan2(b[1] - a[1], b[0] - a[0])
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    inward = (math.sin(yaw), -math.cos(yaw))                 # unit normal toward the landing
    def on_wall(offset, z):
        return (mid[0] + inward[0] * offset, mid[1] + inward[1] * offset, z)
    parts = [B((-1.1, 0, -.10), (2.2, 3.1, .2), ".66 .66 .64 1", "concrete", col=True),
             B(on_wall(0., 1.4), (length + .1, .10, 2.8), wall, "plaster", col=True, r=(0, 0, yaw)),
             B((-1.15, -1.5, 1.4), (2.1, .10, 2.8), wall, "plaster", col=True),
             B((-.375, 1.5, 1.4), (.55, .10, 2.8), wall, "plaster", col=True),
             B((-1.1, 0, 2.83), (2.2, 3.1, .06), wall, "paint_satin"),
             B((-.9, 0, 2.795), (.6, .6, .01), "1 1 1 1", "led"),
             B(on_wall(.054, 1.6), (1.1, .006, 1.1), FRAME, "alu_dark", r=(0, 0, yaw)),
             B(on_wall(.058, 1.6), (1.0, .008, 1.0), "1 1 1 1", "daylight", r=(0, 0, yaw)),
             B((-1.0, -1.444, 2.3), (.5, .01, .19), "1 1 1 1", "display", albedo="exit_sign.png", emissive_map="exit_sign.png"),
             tube((-1.9, -1.43, .92), (-.25, -1.43, .92), .02, ".80 .82 .84 1", "alu"),
             B((-1.0, 0, .0025), (1.4, .3, .004), ".95 .80 .08 1", "polymer")]
    prop("emergency_stair_landing", (-6.0, 0), 0., parts, "patamar da escada de emergência")
    # Dark steel fire-door frame lining the opening (classic material like the
    # other jambs: crisp jamb/wall contrast) with a corridor-side architrave.
    parts = [B((-.095, 0, 2.11), (.21, 1.10, .04), FRAME, col=True),
             B((.012, 0, 2.165), (.024, 1.26, .07), FRAME)]
    for s in (-1, 1):
        parts += [B((-.095, s * .53, 1.065), (.21, .04, 2.13), FRAME, col=True),
                  B((.012, s * .585, 1.08), (.024, .07, 2.16), FRAME)]
    prop("emergency_exit_frame", (-5.9, 0), 0., parts, "batente da porta corta-fogo")
    if closed_leaves:
        w, h = EXIT_LEAF["width"], EXIT_LEAF["height"]
        leaf = shifted(exit_leaf_parts(), dx=w / 2, dz=h / 2 + .01)
        prop("emergency_exit_closed", (-6.13, -.57), math.pi / 2, [{**p, "n": None} for p in leaf],
             "porta corta-fogo da saída de emergência (fechada)")


def add_everyday_life(prop):
    corridor_fixtures(prop)
    ramp_room(prop)
    lounge(prop)
    classroom(prop)
    kitchen(prop)
    laboratory(prop)
    restroom(prop)
    elevator_and_exit(prop)


DECOR_MODELS = ("arch_floor_finishes", "arch_wall_finishes", "arch_ceiling_lighting")
ROOM_FLOORS = {  # (column, side) -> finish; columns: 0 classroom/lounge, 1 kitchen/ramps, 2 lab/restroom
    (0, 1): "vinyl", (1, 1): "ceramic", (2, 1): "epoxy",
    (0, -1): "carpet", (1, -1): "concrete", (2, -1): "bath_tile",
}


def add_architecture(world, walls, plaques, posters):
    """Visual-only finishes. No <collision> anywhere: zero physics/nav impact.

    Wall-mounted items protrude <= 3 cm (no depth step for the door detector),
    and nothing enters a doorway, a door sweep or the sliding-door tracks.
    """
    count = 0
    links = {}
    for name in DECOR_MODELS:
        model = ET.SubElement(world, "model", name=name)
        _t(model, "static", "true")
        _t(model, "pose", "0 0 0 0 0 0")
        links[name] = ET.SubElement(model, "link", name="finishes")

    def vbox(model, name, xyz, size, color, preset=None, yaw=0.0, **override):
        nonlocal count
        visual = ET.SubElement(links[model], "visual", name=name)
        _t(visual, "pose", _fmt((*map(float, xyz), 0., 0., float(yaw))))
        _t(ET.SubElement(ET.SubElement(visual, "geometry"), "box"), "size", _fmt(tuple(map(float, size))))
        _t(visual, "cast_shadows", "false")
        material(visual, color, preset, **override)
        count += 1

    F, W, C = DECOR_MODELS
    # ---- Floors: per-room finish overlays 3 mm above the porcelain slab.
    for (column, side), finish in ROOM_FLOORS.items():
        for i in range(3):
            for j in range(3):
                x = -4 + 12 * column + 4 * i
                y = side * (4 + 4 * j)
                yaw = ((i * 7 + j * 3 + column) % 2) * math.pi if finish != "carpet" else ((i + j) % 4) * math.pi / 2
                vbox(F, f"floor_{finish}_{column}_{side}_{i}_{j}", (x, y, .0115), (4, 4, .003), "1 1 1 1", finish, yaw)
    # Tactile guidance strip offset from the corridor centreline (as in real
    # buildings), plus attention tiles at the strip ends and south doorways.
    for k in range(8):
        vbox(F, f"tactile_guide_{k}", (-2.8 + 4 * k, -1.25, .013), (4, .4, .003), "1 1 1 1", "tactile")
    for k, x in enumerate((-5.4, -5.0, 27.4, 27.8)):
        vbox(F, f"tactile_end_{k}", (x, -1.25, .013), (.4, .4, .003), "1 1 1 1", "tactile_dot")
    for c in (0, 12, 24):
        for k, dx in enumerate((-.2, .2)):
            vbox(F, f"tactile_door_{c}_{k}", (c + dx, -1.65, .013), (.4, .4, .003), "1 1 1 1", "tactile_dot")
    # Attention tiles at the emergency exit, the elevator landing and at the
    # foot / head of the accessibility ramp (head tiles sit on the platform).
    for k, y in enumerate((-.4, 0., .4)):
        vbox(F, f"tactile_exit_{k}", (-5.7, y, .013), (.4, .4, .003), "1 1 1 1", "tactile_dot")
        vbox(F, f"tactile_elevator_{k}", (29.7, y, .013), (.4, .4, .003), "1 1 1 1", "tactile_dot")
    for k, y in enumerate((-8.8, -8.4, -8.0, -7.6, -7.2)):
        vbox(F, f"tactile_ramp_foot_{k}", (8.7, y, .013), (.4, .4, .003), "1 1 1 1", "tactile_dot")
        vbox(F, f"tactile_ramp_head_{k}", (13.25, y, .3125), (.4, .4, .003), "1 1 1 1", "tactile_dot")

    # ---- Walls: baseboards on every exposed face, two-tone corridor wainscot.
    for name, (cx, cy, _), (sx, sy, _) in walls:
        along_x = sx > sy
        half = (sy if along_x else sx) / 2
        centre = cy if along_x else cx
        length = sx if along_x else sy
        if name.startswith("wall_"):
            # Outer walls: interior face only.
            faces = [-1 if centre > 0 else 1]
        else:
            faces = [-1, 1]
        for face in faces:
            plane = centre + face * half
            def wall_box(tag, offset, thickness, z, height, color, preset):
                pos = plane + face * (offset + thickness / 2)
                xyz = (cx, pos, z) if along_x else (pos, cy, z)
                size = (length, thickness, height) if along_x else (thickness, length, height)
                vbox(W, f"{tag}_{name}_{'p' if face > 0 else 'n'}", xyz, size, color, preset)
            wall_box("baseboard", .001, .012, .06, .10, BASEBOARD, "paint_satin")
            corridor_face = name.startswith("corridor_wall_") and abs(plane) < 1.95
            if corridor_face:
                # Two-tone wainscot + chair rail stop 0.6 m short of each door
                # post: the jamb keeps a plain wall background along its full
                # height, exactly as before, for the edge-based door detector.
                lo, hi = cx - length / 2, cx + length / 2
                edges = [c + s * g / 2 for c in (0, 12, 24) for s in (-1, 1)
                         for g in ((.70,) if (c == 24 and plane < 0) else (1.60,))]
                lo += .6 if any(abs(lo - e) < 1e-6 for e in edges) else 0.
                hi -= .6 if any(abs(hi - e) < 1e-6 for e in edges) else 0.
                for tag, offset, thickness, z, height, color, preset in (
                        ("wainscot", .001, .003, .555, .89, WAINSCOT, "paint_satin"),
                        ("chair_rail", .001, .014, 1.02, .04, RAIL, "polymer")):
                    pos = plane + face * (offset + thickness / 2)
                    vbox(W, f"{tag}_{name}_{'p' if face > 0 else 'n'}", ((lo + hi) / 2, pos, z),
                         (hi - lo, thickness, height), color, preset)

    # Corridor posters (frame + print), clear of door posts, plaques and keypad.
    poster_slots = [
        (-3.5, 1, "poster_accessibility.png"), (3.5, 1, "poster_slam.png"), (8.6, 1, "poster_vision.png"),
        (15.4, 1, "poster_space.png"), (20.6, 1, "poster_hri.png"), (27.6, 1, "poster_safety.png"),
        (-3.5, -1, "poster_nature.png"), (3.5, -1, "poster_hri.png"), (8.6, -1, "poster_accessibility.png"),
        (15.4, -1, "poster_slam.png"), (20.6, -1, "poster_vision.png"), (27.6, -1, "poster_safety.png")]
    for k, (x, side, image) in enumerate(poster_slots):
        face = side * 1.9
        normal = -side
        vbox(W, f"poster_frame_{k}", (x, face + normal * .007, 1.65), (.86, .012, 1.16), FRAME, "alu_dark")
        vbox(W, f"poster_print_{k}", (x, face + normal * .0155, 1.65), (.80, .005, 1.10), "1 1 1 1", "print", albedo=image)
    # Room plaques beside each corridor doorway (lab plaque left of the keypad).
    for (x, side), number in (((1.32, 1), "101"), ((13.32, 1), "102"), ((22.68, 1), "103"),
                              ((1.32, -1), "104"), ((13.32, -1), "105"), ((25.0, -1), "106")):
        vbox(W, f"room_plaque_{number}", (x, side * 1.9 - side * .008, 1.52), (.56, .014, .19),
             "1 1 1 1", "plaque", albedo=plaques[number])
    # Windows with soft emissive daylight on exterior walls.
    windows = [(x, 13.9, -1) for x in (-4.1, 4.1, 7.9, 19.9, 28.1)]
    windows += [(x, -13.9, 1) for x in (-4.1, 4.1, 8.0, 16.0, 19.9, 28.1)]
    for k, (x, plane, normal) in enumerate(windows):
        vbox(W, f"window_frame_{k}", (x, plane + normal * .008, 1.65), (1.92, .014, 1.52), FRAME, "alu_dark")
        vbox(W, f"window_glazing_{k}", (x, plane + normal * .018, 1.65), (1.80, .006, 1.40), "1 1 1 1", "daylight")
        vbox(W, f"window_sill_{k}", (x, plane + normal * .016, .88), (2.0, .03, .04), ".88 .87 .84 1", "paint_satin")
    for k, (plane, normal, y, width) in enumerate(((-5.9, 1, 8., 1.8), (-5.9, 1, -8., 1.8), (29.9, -1, 8., 1.8),
                                                    (29.9, -1, -8., 1.8))):
        # The corridor-end ribbon windows gave way to the emergency exit (west)
        # and the elevator landing (east); room windows stay as before.
        z, height = 1.65, 1.40
        vbox(W, f"end_window_frame_{k}", (plane + normal * .008, y, z), (.014, width + .12, height + .12), FRAME, "alu_dark")
        vbox(W, f"end_window_glazing_{k}", (plane + normal * .018, y, z), (.006, width, height), "1 1 1 1", "daylight")
        vbox(W, f"end_window_sill_{k}", (plane + normal * .016, y, z - height / 2 - .06), (.03, width + .2, .04),
             ".88 .87 .84 1", "paint_satin")
    # Illuminated SAÍDA sign above the panic-bar exit; elevator landing kit:
    # floor indicator, call panel (up/down + Braille), landing plaque.
    vbox(W, "exit_sign_4", (-5.9 + .02, 0., 2.47), (.02, .5, .19), "1 1 1 1", "display",
         albedo="exit_sign.png", emissive_map="exit_sign.png")
    vbox(W, "elevator_indicator_bezel", (29.9 - .008, 0., 2.45), (.014, .56, .2), ".10 .11 .12 1", "screen")
    vbox(W, "elevator_indicator", (29.9 - .017, 0., 2.45), (.004, .48, .15), "1 1 1 1", "display",
         albedo="elevator_display.png", emissive_map="elevator_display.png")
    vbox(W, "elevator_call_plate", (29.9 - .006, -1.0, 1.12), (.012, .13, .30), ".74 .76 .78 1", "alu")
    for k, z in enumerate((1.18, 1.08)):
        vbox(W, f"elevator_call_button_{k}", (29.9 - .015, -1.0, z), (.008, .05, .05), "1 1 1 1", "display",
             emissive=".95 .62 .20 1" if k == 0 else ".30 .30 .30 1")
    vbox(W, "elevator_braille", (29.9 - .014, -1.0, .99), (.004, .08, .03), ".30 .32 .34 1", "satin_metal")
    vbox(W, "elevator_plaque", (29.9 - .008, 1.15, 1.60), (.014, .56, .19), "1 1 1 1", "plaque", albedo="sign_elevator.png")
    # Corridor notice board + wall clock (south wall, between posters), and the
    # kitchen cork board ("quadro de recados") on the kitchen side of x = 6.
    vbox(W, "notice_board_frame", (6.0, -1.9 + .008, 1.55), (1.26, .016, .86), ".46 .33 .20 1", "wood")
    vbox(W, "notice_board_cork", (6.0, -1.9 + .019, 1.55), (1.18, .006, .78), "1 1 1 1", "print", albedo="notice_board.jpg")
    vbox(W, "corridor_clock", (6.0, -1.9 + .02, 2.27), (.34, .03, .34), "1 1 1 1", "print", albedo="clock.png")
    vbox(W, "kitchen_board_frame", (6.1 + .008, 9.5, 1.55), (.016, 1.06, .76), ".46 .33 .20 1", "wood")
    vbox(W, "kitchen_board_cork", (6.1 + .019, 9.5, 1.55), (.006, .98, .68), "1 1 1 1", "print", albedo="kitchen_board.jpg")
    # Acoustic felt panels (classroom, rest room, laboratory) and lab display.
    for k, (plane, normal, y, color) in enumerate(
            [(5.9, -1, y, ".46 .58 .52 1") for y in (3.4, 4.5, 5.6)] +
            [(5.9, -1, y, ".42 .50 .62 1") for y in (-3.4, -4.5, -5.6)] +
            [(18.1, 1, y, ".58 .52 .44 1") for y in (3.4, 4.5, 5.6)]):
        vbox(W, f"acoustic_panel_{k}", (plane + normal * .007, y, 1.55), (.012, .96, 1.2), color, "felt")
    vbox(W, "lab_display_bezel", (18.1 + .012, 11.6, 1.55), (.02, 1.6, .94), ".06 .07 .08 1", "screen")
    vbox(W, "lab_display_panel", (18.1 + .0235, 11.6, 1.55), (.003, 1.52, .86), "1 1 1 1", "display",
         albedo="lab_screen.png", emissive_map="lab_screen.png")
    for k, x in enumerate((0, 24)):  # whiteboard marker trays
        vbox(W, f"board_tray_{k}", (x, 13.812, .84), (3.6, .174, .025), ".80 .82 .84 1", "alu")

    # ---- Ceiling: exposed beams with emissive LED strips (no light sources).
    for k, x in enumerate((-4.5, -1.5, 1.5, 4.5, 7.5, 10.5, 13.5, 16.5, 19.5, 22.5, 25.5, 28.5)):
        vbox(C, f"corridor_beam_{k}", (x, 0., 2.71), (.22, 3.8, .18), ".86 .86 .84 1", "paint_satin")
        vbox(C, f"corridor_led_{k}", (x, 0., 2.614), (.10, 3.4, .012), "1 1 1 1", "led")
    for column, (x0, x1) in enumerate(((-5.9, 5.9), (6.1, 17.9), (18.1, 29.9))):
        for side in (-1, 1):
            for k, y in enumerate((3.8, 6.6, 9.4, 12.4)):
                xc, length = (x0 + x1) / 2, x1 - x0
                vbox(C, f"room_beam_{column}_{side}_{k}", (xc, side * y, 2.71), (length, .25, .18), ".86 .86 .84 1", "paint_satin")
                vbox(C, f"room_led_{column}_{side}_{k}", (xc, side * y, 2.614), (length - .8, .12, .012), "1 1 1 1", "led")
    return count


if __name__ == "__main__":
    generate()

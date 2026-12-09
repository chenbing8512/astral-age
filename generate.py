#!/usr/bin/env python3
"""Astral Age Sprint: generate the 60 s vertical pilot video, fully procedural.

Everything is drawn/synthesised by this program: nebula skies (numpy noise
colourised through 80s airbrush palettes), chrome geometry, glowing sigils,
a hooded-traveller silhouette, and a synth-pad score (numpy sines). No
borrowed footage, art, music or characters. Output: video.mp4 (720x1280,
24 fps, H.264 + AAC) and the 8-still sheet keyframes.jpg (exact kit commands).

Five 12 s shots: 1 The Traveller (ridge, sigil in the sky), 2 Chrome
Geometry (torus + pyramid over a nebula sea), 3 The Sigil Gate (giant
rotating sigil, traveller walks toward it), 4 Starflight (warp streaks,
chrome shards), 5 Return (traveller with a glowing orb, title fades in).
The traveller appears in the first shot and returns in the last.
"""
import math
import os
import random
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

W, H = 720, 1280
FPS = 24
DUR = 60
NFRAMES = FPS * DUR
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"

rng = random.Random(19860711)
np_rng = np.random.default_rng(19860711)


# ---------------------------------------------------------------- palettes
def lerp_palette(stops, n=256):
    """stops: [(pos 0..1, (r,g,b)), ...] -> (n,3) uint8 lookup table."""
    xs = [s[0] for s in stops]
    lut = np.zeros((n, 3), dtype=np.uint8)
    for c in range(3):
        ys = [s[1][c] for s in stops]
        lut[:, c] = np.interp(np.linspace(0, 1, n), xs, ys)
    return lut


PALETTES = [
    # shot 1: violet / magenta dusk
    lerp_palette([(0.0, (8, 4, 26)), (0.35, (38, 12, 78)), (0.6, (96, 26, 110)),
                  (0.8, (176, 48, 120)), (1.0, (255, 128, 80))]),
    # shot 2: teal / deep blue sea
    lerp_palette([(0.0, (3, 10, 30)), (0.35, (10, 34, 84)), (0.6, (16, 92, 128)),
                  (0.8, (40, 170, 170)), (1.0, (150, 230, 220))]),
    # shot 3: deep violet / gold gate
    lerp_palette([(0.0, (10, 4, 30)), (0.4, (48, 16, 92)), (0.65, (110, 40, 130)),
                  (0.85, (200, 120, 60)), (1.0, (255, 200, 110))]),
    # shot 4: dark blue / magenta warp
    lerp_palette([(0.0, (4, 4, 24)), (0.35, (24, 14, 70)), (0.6, (90, 24, 110)),
                  (0.8, (180, 40, 130)), (1.0, (255, 90, 140))]),
    # shot 5: dawn -- violet sky, orange horizon
    lerp_palette([(0.0, (12, 6, 36)), (0.4, (60, 20, 96)), (0.65, (150, 52, 120)),
                  (0.85, (235, 110, 80)), (1.0, (255, 190, 110))]),
]


def make_nebula(pal_idx, seed, blobs=7):
    """Smooth cloudy sky: low-res noise + soft coloured blobs, colourised."""
    r = np.random.default_rng(seed)
    small = r.random((40, 23)).astype(np.float32)
    field = np.array(Image.fromarray((small * 255).astype(np.uint8))
                     .resize((W + 80, H + 80), Image.BICUBIC), dtype=np.float32) / 255.0
    # coloured blobs
    xs, ys = np.meshgrid(np.linspace(0, 1, W + 80), np.linspace(0, 1, H + 80))
    for _ in range(blobs):
        cx, cy = r.random(), r.random()
        sx, sy = 0.15 + 0.25 * r.random(), 0.10 + 0.20 * r.random()
        amp = 0.25 + 0.55 * r.random()
        field += amp * np.exp(-(((xs - cx) / sx) ** 2 + ((ys - cy) / sy) ** 2))
    # horizon warmth at the bottom
    field += 0.55 * np.clip((ys - 0.62) / 0.38, 0, 1) ** 2
    field = np.clip(field / field.max(), 0, 1)
    lut = PALETTES[pal_idx]
    idx = (field * 255).astype(np.uint8)
    return Image.fromarray(lut[idx]).convert("RGB")


def make_stars(seed, n=420):
    r = random.Random(seed)
    stars = []
    for _ in range(n):
        stars.append((r.uniform(0, W + 80), r.uniform(0, H + 80),
                      r.uniform(0.6, 2.2), r.uniform(0, 6.28),
                      r.uniform(0.4, 1.0)))
    return stars


def draw_stars(img, stars, t, ox, oy):
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for (x, y, rad, ph, base) in stars:
        a = base * (0.55 + 0.45 * math.sin(t * 1.7 + ph))
        v = int(255 * a)
        d.ellipse([x - ox - rad, y - oy - rad, x - ox + rad, y - oy + rad],
                  fill=(255, 255, 255, v))
    img.alpha_composite(ov)


def glow_layer(size):
    return Image.new("RGBA", size, (0, 0, 0, 0))


def apply_glow(img, layer, blur=14):
    blurred = layer.filter(ImageFilter.GaussianBlur(blur))
    img.alpha_composite(blurred)
    img.alpha_composite(layer)


def draw_sigil(d, cx, cy, R, t, color, width=4):
    """Concentric rings, radial ticks and small glyph diamonds."""
    d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=color, width=width)
    d.ellipse([cx - R * 0.78, cy - R * 0.78, cx + R * 0.78, cy + R * 0.78],
              outline=color, width=2)
    d.ellipse([cx - R * 0.34, cy - R * 0.34, cx + R * 0.34, cy + R * 0.34],
              outline=color, width=2)
    for k in range(12):
        a = t * 0.25 + k * math.pi / 6
        x1 = cx + R * 0.82 * math.cos(a)
        y1 = cy + R * 0.82 * math.sin(a)
        x2 = cx + R * 0.96 * math.cos(a)
        y2 = cy + R * 0.96 * math.sin(a)
        d.line([x1, y1, x2, y2], fill=color, width=3)
    for k in range(8):
        a = -t * 0.18 + k * math.pi / 4 + math.pi / 8
        gx = cx + R * 0.56 * math.cos(a)
        gy = cy + R * 0.56 * math.sin(a)
        s = 10
        d.polygon([(gx, gy - s), (gx + s, gy), (gx, gy + s), (gx - s, gy)],
                  outline=color, width=2)


def draw_traveller(d, x, y, s, rim=(190, 160, 255)):
    """Hooded silhouette standing on the ground at (x, y), height s."""
    # rim light: same shape shifted 3 px up-left in violet, then black on top
    def shape(dx, dy, fill):
        # hood
        d.ellipse([x - 0.16 * s + dx, y - 0.98 * s + dy,
                   x + 0.16 * s + dx, y - 0.66 * s + dy], fill=fill)
        # cloak body
        d.polygon([(x - 0.13 * s + dx, y - 0.78 * s + dy),
                   (x + 0.13 * s + dx, y - 0.78 * s + dy),
                   (x + 0.30 * s + dx, y + dy),
                   (x + 0.10 * s + dx, y - 0.06 * s + dy),
                   (x - 0.05 * s + dx, y + dy),
                   (x - 0.30 * s + dx, y + dy)], fill=fill)
        # staff (tucked against the cloak's edge so it reads as held)
        d.line([x + 0.30 * s + dx, y - 1.05 * s + dy,
                x + 0.30 * s + dx, y - 0.02 * s + dy], fill=fill, width=max(3, int(s * 0.03)))
    shape(-3, -3, rim)
    shape(0, 0, (6, 4, 14))


def draw_ridge(d, y0, seed, color=(5, 3, 12)):
    r = random.Random(seed)
    pts = [(-10, H + 10)]
    x = -10
    while x < W + 10:
        pts.append((x, y0 + r.uniform(-26, 26)))
        x += r.uniform(50, 130)
    pts.append((W + 10, H + 10))
    d.polygon(pts, fill=color)


def chrome_torus(d, cx, cy, rx, ry, t, base=(150, 170, 200)):
    """A ring shaded like chrome: dark top, bright lower rim."""
    for k, shade in enumerate([0.35, 0.55, 0.8, 1.0, 1.15]):
        w = 16 - k * 3
        col = tuple(min(255, int(c * shade)) for c in base)
        d.ellipse([cx - rx, cy - ry + k * 2, cx + rx, cy + ry + k * 2],
                  outline=col, width=max(2, w))
    # moving highlight: small and soft, so it reads as light on chrome
    a = t * 0.9
    hx = cx + rx * 0.85 * math.cos(a)
    hy = cy + ry * 0.85 * math.sin(a)
    d.ellipse([hx - 14, hy - 7, hx + 14, hy + 7], fill=(255, 255, 255, 140))


def chrome_pyramid(d, cx, cy, s, t):
    top = (cx, cy - s)
    left = (cx - s * 0.8, cy + s * 0.6)
    right = (cx + s * 0.8, cy + s * 0.6)
    mid = (cx, cy + s * 0.6)
    d.polygon([top, left, mid], fill=(90, 100, 130))
    d.polygon([top, mid, right], fill=(190, 205, 235))
    d.line([top, left], fill=(255, 255, 255), width=3)
    d.line([top, right], fill=(255, 255, 255), width=3)


def draw_text_glow(img, text, font, cx, y, color=(255, 230, 180)):
    layer = glow_layer(img.size)
    d = ImageDraw.Draw(layer)
    bbox = d.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    d.text((cx - tw / 2, y), text, font=font, fill=color + (255,))
    apply_glow(img, layer, blur=10)


# ------------------------------------------------------------------- shots
# Precompute per-shot backgrounds and stars once.
BASES = [make_nebula(i, 100 + i) for i in range(5)]
STARS = [make_stars(200 + i) for i in range(5)]


def render_frame(f):
    t = f / FPS
    shot = min(4, int(t // 12))
    st = t - shot * 12  # seconds inside the shot
    img = BASES[shot].crop((40, 40, 40 + W, 40 + H)).convert("RGBA")
    draw_stars(img, STARS[shot], t, 40, 40)
    d = ImageDraw.Draw(img)

    if shot == 0:
        # The Traveller: ridge, hooded figure, sigil pulsing in the sky.
        draw_ridge(d, 980, 11)
        glow = glow_layer(img.size)
        gd = ImageDraw.Draw(glow)
        pulse = 1 + 0.06 * math.sin(st * 1.4)
        draw_sigil(gd, 360, 330, int(150 * pulse), st, (255, 210, 130, 255), width=5)
        apply_glow(img, glow, blur=16)
        draw_sigil(d, 360, 330, int(150 * pulse), st, (255, 230, 170), width=3)
        draw_traveller(d, 360, 985, 300)
    elif shot == 1:
        # Chrome Geometry: torus + pyramid over a nebula sea.
        glow = glow_layer(img.size)
        gd = ImageDraw.Draw(glow)
        gd.ellipse([60, 900, 660, 1180], fill=(40, 190, 180, 90))
        apply_glow(img, glow, blur=40)
        chrome_torus(d, 360, 430, 230 + 20 * math.sin(st * 0.7),
                     95 + 10 * math.sin(st * 0.7), st)
        chrome_pyramid(d, 360, 830, 150, st)
    elif shot == 2:
        # The Sigil Gate: giant rotating sigil, traveller walking to it.
        # Narrow light beam first, so the sigil stays crisp on top of it.
        walk = 300 + 60 * math.sin(st * 0.9)
        beam = glow_layer(img.size)
        bd = ImageDraw.Draw(beam)
        bd.polygon([(345, 600), (375, 600), (walk + 45, 1060), (walk - 45, 1060)],
                   fill=(255, 220, 140, 45))
        apply_glow(img, beam, blur=14)
        glow = glow_layer(img.size)
        gd = ImageDraw.Draw(glow)
        draw_sigil(gd, 360, 560, 300, st, (255, 200, 110, 255), width=7)
        apply_glow(img, glow, blur=22)
        draw_sigil(d, 360, 560, 300, st, (255, 225, 160), width=4)
        draw_ridge(d, 1060, 22)
        draw_traveller(d, walk, 1065, 150)
    elif shot == 3:
        # Starflight: warp streaks + chrome shards rushing past.
        cx, cy = 360, 620
        for k in range(70):
            a = (k * 2.39996) % (2 * math.pi)  # golden-angle spread
            r0 = 30 + ((k * 37 + st * 420) % 620)
            r1 = r0 + 40 + 90 * (r0 / 650)
            x0, y0 = cx + r0 * math.cos(a), cy + r0 * math.sin(a) * 1.4
            x1, y1 = cx + r1 * math.cos(a), cy + r1 * math.sin(a) * 1.4
            v = int(120 + 135 * (r0 / 650))
            d.line([x0, y0, x1, y1], fill=(255, 255, 255, v), width=3)
        for k in range(9):
            a = k * 0.7 + st * 0.25
            r = 180 + 90 * math.sin(st * 0.8 + k)
            x, y = cx + r * math.cos(a), cy + r * math.sin(a) * 1.3
            s = 26 + 10 * math.sin(st + k)
            d.polygon([(x, y - s), (x + s * 0.7, y), (x, y + s), (x - s * 0.7, y)],
                      fill=(170, 190, 220))
            d.polygon([(x, y - s), (x + s * 0.7, y), (x, y + s)],
                      fill=(235, 245, 255))
    else:
        # Return: traveller with a glowing orb, dawn, title fades in.
        draw_ridge(d, 980, 33)
        glow = glow_layer(img.size)
        gd = ImageDraw.Draw(glow)
        gd.ellipse([300, 130, 420, 250], fill=(255, 210, 130, 160))
        apply_glow(img, glow, blur=16)
        # small sky sigil: sharp rings only, so it does not blur into a disc
        draw_sigil(d, 360, 190, 62, st, (255, 220, 150), width=3)
        draw_traveller(d, 360, 985, 300)
        # glowing orb above the staff
        orb = glow_layer(img.size)
        od = ImageDraw.Draw(orb)
        oy = 985 - 1.05 * 300 + 40 * math.sin(st * 1.2)
        od.ellipse([360 + 0.30 * 300 - 34, oy - 34, 360 + 0.30 * 300 + 34, oy + 34],
                   fill=(255, 240, 190, 255))
        apply_glow(img, orb, blur=24)
        # title fades in over the first 4 s of the shot; anchored centre so
        # it can never clip at the frame edges
        alpha = min(1.0, max(0.0, (st - 1.0) / 4.0))
        if alpha > 0:
            title = Image.new("RGBA", img.size, (0, 0, 0, 0))
            td = ImageDraw.Draw(title)
            f_big = ImageFont.truetype(FONT_SERIF, 72)
            td.text((W / 2, 1100), "ASTRAL AGE", font=f_big,
                    fill=(255, 232, 190, int(255 * alpha)), anchor="mm")
            f_small = ImageFont.truetype(FONT, 30)
            td.text((W / 2, 1190), "·  A  P I L O T  ·", font=f_small,
                    fill=(200, 220, 255, int(220 * alpha)), anchor="mm")
            apply_glow(img, title, blur=8)

    return img.convert("RGB")


# ------------------------------------------------------------------- audio
def make_audio(path):
    sr = 44100
    n = sr * DUR
    tt = np.arange(n) / sr
    # chord progression, one chord per 15 s: Am9, Fmaj7, Cmaj7, Gadd9
    chords = [
        [110.00, 164.81, 196.00, 246.94, 261.63],
        [87.31, 110.00, 130.81, 164.81, 196.00],
        [130.81, 164.81, 196.00, 246.94, 329.63],
        [98.00, 123.47, 146.83, 220.00, 293.66],
    ]
    sig = np.zeros(n)
    for ci, freqs in enumerate(chords):
        a = ci * 15 * sr
        b = min(n, a + 15 * sr)
        seg = tt[a:b] - tt[a]
        env = np.minimum(1.0, seg / 3.0) * np.minimum(1.0, (b - a) / sr - seg) ** 0.5
        env = np.clip(env, 0, 1)
        # 2 s crossfade with the next chord
        xfade = np.clip((seg - 13.0) / 2.0, 0, 1)
        env *= (1 - xfade)
        chord = np.zeros(b - a)
        for fq in freqs:
            chord += (np.sin(2 * np.pi * fq * seg)
                      + 0.35 * np.sin(2 * np.pi * fq * 2.003 * seg)
                      + 0.18 * np.sin(2 * np.pi * fq * 3.01 * seg))
        chord *= 0.16 * env
        # slow tremolo, slightly different L/R
        sig[a:b] += chord * (0.85 + 0.15 * np.sin(2 * np.pi * 0.11 * seg))
    # low drone on A1
    sig += 0.10 * np.sin(2 * np.pi * 55.0 * tt)
    # sparse pentatonic sparkle notes (A C D E G)
    scale = [440.0, 523.25, 587.33, 659.25, 783.99, 880.0]
    for i in range(26):
        t0 = 2.0 + i * 2.3 + rng.uniform(-0.5, 0.5)
        fq = scale[rng.randrange(len(scale))]
        idx = np.arange(int(t0 * sr), min(n, int((t0 + 2.5) * sr)))
        env = np.exp(-(idx / sr - t0) * 1.6)
        sig[idx] += 0.12 * env * np.sin(2 * np.pi * fq * (idx / sr - t0))
    # master fade in/out and normalise
    fade = np.minimum(1.0, tt / 2.0) * np.minimum(1.0, (DUR - tt) / 3.0)
    sig *= fade
    sig /= np.max(np.abs(sig)) * 1.05
    sig = np.clip(sig, -0.95, 0.95)
    stereo = np.stack([sig, sig * 0.98], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def main():
    audio = os.path.join(OUT_DIR, "audio.wav")
    print("synthesising audio ...", flush=True)
    make_audio(audio)
    print("rendering video ...", flush=True)
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-",
           "-i", audio,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21",
           "-preset", "medium",
           "-c:a", "aac", "-b:a", "128k",
           "-shortest", os.path.join(OUT_DIR, "video.mp4")]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(NFRAMES):
        proc.stdin.write(render_frame(f).tobytes())
        if f % 240 == 0:
            print(f"  frame {f}/{NFRAMES} ({f / FPS:.0f}s)", flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        sys.exit(f"ffmpeg failed with code {proc.returncode}")
    print("done: video.mp4", flush=True)


if __name__ == "__main__":
    main()

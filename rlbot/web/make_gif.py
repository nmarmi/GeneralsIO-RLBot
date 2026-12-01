"""Render a saved replay (.npz) to an animated GIF, full board view (no fog).

    python -m rlbot.web.make_gif runs/s3_mix18/replays/it00159_hunter_g0.npz rlbot/docs/img/s3_vs_hunter.gif
    python -m rlbot.web.make_gif FILE OUT.gif --every 2 --fps 15 --cell 22

Red = seat 0 (the learner in training replays), blue = seat 1.
"""
from __future__ import annotations

import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont

RED, BLUE, LAND, MTN, CITY, LINE = (217, 72, 59), (60, 111, 216), (220, 220, 220), (110, 110, 110), (128, 128, 128), (27, 29, 34)


def frames(path, every=2, cell=22):
    z = np.load(path)
    m = z["state_mountains"][0]
    H = int(np.max(np.nonzero(~m.all(1))[0])) + 1   # crop mountain padding (variable-size runs)
    W = int(np.max(np.nonzero(~m.all(0))[0])) + 1
    armies, own = z["state_armies"][:, :H, :W], z["state_ownership"][:, :, :H, :W]
    gens, castles, m = z["state_generals"][:, :H, :W], z["state_castles"][0, :H, :W], m[:H, :W]
    names = [str(n) for n in z["names"]]
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", int(cell * .42))
    except OSError:
        font = ImageFont.load_default()
    T = armies.shape[0]
    idx = list(range(0, T, every)) + [T - 1] * 12  # hold the last frame
    bar = 22
    for t in idx:
        img = Image.new("RGB", (W * cell, H * cell + bar), LINE)
        d = ImageDraw.Draw(img)
        for r in range(H):
            for c in range(W):
                x, y = c * cell, r * cell + bar
                o = 0 if own[t, 0, r, c] else 1 if own[t, 1, r, c] else -1
                col = MTN if m[r, c] else RED if o == 0 else BLUE if o == 1 else CITY if castles[r, c] else LAND
                d.rectangle([x, y, x + cell - 2, y + cell - 2], fill=col)
                if gens[t, r, c]:
                    d.rectangle([x + 1, y + 1, x + cell - 3, y + cell - 3], outline=(236, 206, 112), width=2)
                a = int(armies[t, r, c])
                if a > 0 and not m[r, c]:
                    d.text((x + cell / 2 - 1, y + cell / 2 - 1), str(a), fill=(255, 255, 255) if o >= 0 or castles[r, c]
                           else (30, 30, 30), font=font, anchor="mm")
        land = [int(own[t, i].sum()) for i in (0, 1)]
        army = [int(armies[t][own[t, i]].sum()) for i in (0, 1)]
        d.text((4, 4), f"{names[0]} {land[0]}/{army[0]}", fill=RED, font=font)
        d.text((W * cell - 4, 4), f"{names[1]} {land[1]}/{army[1]}", fill=(111, 151, 238), font=font, anchor="ra")
        d.text((W * cell / 2, 4), f"t={t}", fill=(200, 200, 200), font=font, anchor="ma")
        yield img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("out")
    p.add_argument("--every", type=int, default=2, help="keep every k-th tick")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--cell", type=int, default=22)
    a = p.parse_args()
    imgs = list(frames(a.file, a.every, a.cell))
    imgs[0].save(a.out, save_all=True, append_images=imgs[1:], duration=1000 // a.fps, loop=0, optimize=True)
    print(f"{a.out}: {len(imgs)} frames")


if __name__ == "__main__":
    main()

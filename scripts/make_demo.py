"""Render media/demo.mp4 + media/demo.gif: the shipped speed-sign reader run on 12 example images of the public sign set.
Per example: frame (ground-truth box already drawn in the set's example image) -> 128 px crop -> 32x32 -> reader -> top-3 probabilities.
The detector is NOT run (its weights are not in this repo); the box and crop come from the dataset. The reader is run for real
(weights/sign-reader.param/.bin via scripts/ncnn_reader.py).   Needs torch, numpy, Pillow, ffmpeg.
usage: python3 scripts/make_demo.py
"""
import subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ncnn_reader as R

ROOT = R.ROOT
EX = ROOT / "media/dataset_examples"
W, H, FPS = 960, 540, 12
A, AB = "/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
fT, fB, fM, fS, fBig = (ImageFont.truetype(AB, 26), ImageFont.truetype(A, 20), ImageFont.truetype(A, 17), ImageFont.truetype(A, 12), ImageFont.truetype(AB, 64))
BG, GREEN, RED, FG, DIM = (14, 17, 22), (110, 231, 200), (255, 107, 107), (225, 230, 235), (130, 140, 150)
# my reading of each image by eye (no label file is shipped with the examples)
EYE = {0: "110", 1: "30", 2: "40", 3: "50", 4: "60", 5: "70", 6: "unclear", 7: "90", 8: "60", 9: "50 (cut off)", 10: "no-parking sign", 11: "unclear"}
STAGE_S = [1.0, 1.0, 1.4]  # seconds: frame, crop, result


def frame(i, stage, t, layers):
    f = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(f)
    d.text((20, 14), f"Speed-sign reader on example {i + 1}/12", font=fT, fill=GREEN)
    fr = Image.open(EX / f"ex{i:02d}_frame.jpg").convert("RGB").resize((400, 400))
    f.paste(fr, (20, 70)); d.rectangle((20, 70, 420, 470), outline=(70, 80, 90), width=2)
    d.text((20, 476), "1. frame (box = dataset ground truth)", font=fM, fill=DIM)
    if stage >= 1:
        cr = Image.open(EX / f"ex{i:02d}_crop.jpg").convert("RGB")
        c32 = cr.resize((32, 32), Image.BOX)
        f.paste(cr.resize((200, 200)), (450, 90)); d.rectangle((450, 90, 650, 290), outline=GREEN, width=2)
        f.paste(c32.resize((96, 96), Image.NEAREST), (450, 320))
        d.text((450, 296), "2. crop", font=fM, fill=DIM); d.text((450, 420), "32x32 reader input", font=fM, fill=DIM)
    if stage >= 2:
        pr = R.predict(layers, np.asarray(c32)[None])[0]
        order = np.argsort(-pr)[:3]
        d.text((690, 90), "3. reader output", font=fM, fill=DIM)
        top = R.LABELS[order[0]]
        d.text((690, 120), top if top in ("other", "end") else top + " km/h", font=fBig if len(top) < 6 else fT, fill=GREEN)
        y = 230
        for k in order:
            d.rectangle((690, y, 690 + int(220 * pr[k]), y + 20), fill=(60, 140, 125))
            d.text((696, y + 1), f"{R.LABELS[k]}  {pr[k]:.2f}", font=fM, fill=FG); y += 30
        ok = EYE[i].split()[0] == top
        d.text((690, 340), f"by eye: {EYE[i]}", font=fB, fill=DIM)
        if EYE[i] != "unclear":
            d.text((690, 372), "match" if ok else "MISMATCH", font=fB, fill=GREEN if ok else RED)
    d.text((20, 508), "Images: Traffic-sign-detection-VietNam (star092304, Hugging Face), CC BY 4.0 per card (badge: BY-NC). Detector not run; reader run for real.", font=fS, fill=DIM)
    return f


def main():
    layers = R.load()
    out = ROOT / "media/demo.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-vcodec", "libx264", "-crf", "28", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    for i in range(12):
        for st, secs in enumerate(STAGE_S):
            fr = frame(i, st, 0, layers).tobytes()
            for _ in range(int(secs * FPS)): p.stdin.write(fr)
    p.stdin.close(); p.wait()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-vf", "fps=8,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                    str(ROOT / "media/demo.gif")], check=True)


if __name__ == "__main__":
    main()

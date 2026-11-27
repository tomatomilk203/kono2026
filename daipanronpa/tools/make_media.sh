#!/usr/bin/env bash
# 初報映像（mp4）から、サイトが使う media/ 一式を作り直すスクリプト。
# media/ には実在の人物が映った画像・映像が入るため、公開リポジトリにはコミットしない（.gitignore 済み）。
#
# 使い方:  bash daipanronpa/tools/make_media.sh 初報映像.mp4
# 必要なもの: ffmpeg, python3 (Pillow, numpy)
set -euo pipefail

SRC="${1:?初報映像の mp4 を指定してください}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$HERE/media"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT"

frame() { ffmpeg -v error -y -ss "$1" -i "$SRC" -frames:v 1 "$TMP/$2.png"; }

# 静止画の素材になるフレーム（秒）
frame 17    yas       # 矢皿陀 我京（空を背にのぞきこむカット）
frame 24    mono      # 浜辺のモノローグ画面
frame 40    hope      # 「希望でドキドキ わくわく」
frame 56    sagami_in # サガミ登場（よろしくに〜）
frame 75    date      # 2027 7.19
frame 21.0  beach_a   # 浜辺（フェードイン途中・HUDなし）
frame 21.48 beach_b   # 浜辺（明るい・HUDがうっすら出始め）
frame 46    sagami_bg # サガミ登場前の同じ背景
frame 60    sagami    # サガミ
frame 67    logo      # ロゴ
frame 96    kouki     # 幸鬼

python3 - "$TMP" "$OUT" <<'PY'
import sys, numpy as np
from PIL import Image, ImageFilter, ImageDraw
T, O = sys.argv[1], sys.argv[2]
def jpg(name, src):
    Image.open(f'{T}/{src}.png').convert('RGB').resize((1280, 720), Image.LANCZOS).save(f'{O}/{name}.jpg', quality=80, optimize=True, progressive=True)
jpg('kouki', 'kouki')
# 矢皿陀：立ち絵（3:4）と選択用の顔
y = Image.open(f'{T}/yas.png').convert('RGB')
y.crop((700, 0, 1510, 1080)).resize((600, 800), Image.LANCZOS).save(f'{O}/yas.jpg', quality=80, optimize=True, progressive=True)
y.crop((960, 140, 1420, 600)).resize((240, 240), Image.LANCZOS).save(f'{O}/yas_face.jpg', quality=80, optimize=True)

# ロゴ：白地の黒をアルファに変換
im = np.asarray(Image.open(f'{T}/logo.png').convert('L')).astype(np.float32)
bg = np.median(im[:200, :])
a = np.clip((bg - im) / (bg - 30), 0, 1)
ys, xs = np.where(a > 0.25)
y0, y1, x0, x1 = max(0, ys.min() - 12), ys.max() + 12, max(0, xs.min() - 12), xs.max() + 12
A = (a[y0:y1, x0:x1] * 255).astype(np.uint8)
rgba = np.zeros((A.shape[0], A.shape[1], 4), np.uint8); rgba[..., 3] = A
logo = Image.fromarray(rgba, 'RGBA')
logo.resize((1400, round(1400 * logo.height / logo.width)), Image.LANCZOS).save(f'{O}/logo.png', optimize=True)

# 浜辺：明るいフレームを使い、上の角だけ HUD の出ていないフレームで補う
Abr = np.asarray(Image.open(f'{T}/beach_b.png').convert('RGB')).astype(np.float32)
Adk = np.asarray(Image.open(f'{T}/beach_a.png').convert('RGB')).astype(np.float32)
gain = Abr[260:600, 700:1500].reshape(-1, 3).mean(0) / np.maximum(Adk[260:600, 700:1500].reshape(-1, 3).mean(0), 1)
mask = np.zeros(Abr.shape[:2], np.float32); mask[0:250, 0:720] = 1; mask[0:250, 1540:1920] = 1
m = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(28))).astype(np.float32)[..., None] / 255
beach = Abr * (1 - m) + np.clip(Adk * gain, 0, 255) * m
Image.fromarray(beach.astype(np.uint8)).resize((1280, 720), Image.LANCZOS).save(f'{O}/beach.jpg', quality=82, optimize=True, progressive=True)

# サガミ：背景が静止画なので、登場前フレームとの差分で切り抜く（会話ウィンドウより上だけ）
f8 = Image.open(f'{T}/sagami.png').convert('RGB')
f = np.asarray(f8).astype(np.int16); b = np.asarray(Image.open(f'{T}/sagami_bg.png').convert('RGB')).astype(np.int16)
Y = 764
d = (np.abs(f - b).max(axis=2) > 14).astype(np.uint8); d[Y:, :] = 0
mi = Image.fromarray(d * 255, 'L').filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
ImageDraw.floodfill(mi, (2, 2), 128)
fg = (np.asarray(mi) != 128).astype(np.uint8) * 255; fg[Y:, :] = 0
alpha = Image.fromarray(fg, 'L').filter(ImageFilter.GaussianBlur(0.8))
cut = f8.copy(); cut.putalpha(alpha)
ys, xs = np.where(np.asarray(alpha) > 20)
cut = cut.crop((xs.min() - 4, ys.min() - 4, xs.max() + 5, ys.max() + 1))
cut.save(f'{O}/sagami.webp', 'WEBP', quality=88, method=6)
w, h = cut.size
cut.crop((int(w * .22), int(h * .12), int(w * .78), int(h * .12) + int(w * .56))).resize((240, 240), Image.LANCZOS).save(f'{O}/sagami_face.webp', 'WEBP', quality=85)

# ギャラリー（大 1280×720 ／ 小 640×360）
import os
os.makedirs(f'{O}/g', exist_ok=True)
G = [('g01', 'logo'), ('g02', 'date'), ('g03', 'yas'), ('g04', 'mono'), ('g05', 'hope'), ('g06', 'sagami_in'), ('g07', None), ('g08', 'sagami')]
for name, src in G:
    im = Image.open(f'{O}/beach.jpg').convert('RGB') if src is None else Image.open(f'{T}/{src}.png').convert('RGB')
    im.resize((1280, 720), Image.LANCZOS).save(f'{O}/g/{name}.jpg', quality=78, optimize=True, progressive=True)
    im.resize((640, 360), Image.LANCZOS).save(f'{O}/g/{name}s.jpg', quality=72, optimize=True, progressive=True)
PY

# 映像：本編用（720p）と、エピローグの隠し演出用（1:29.6〜最後）
ffmpeg -v error -y -i "$SRC" -vf "scale=1280:-2" -c:v libx264 -preset slow -crf 27 -maxrate 1400k -bufsize 2800k \
  -pix_fmt yuv420p -profile:v high -g 50 -c:a aac -b:a 112k -movflags +faststart "$OUT/trailer.mp4"
ffmpeg -v error -y -ss 89.6 -i "$SRC" -vf "scale=1280:-2" -c:v libx264 -preset slow -crf 27 -pix_fmt yuv420p \
  -c:a aac -b:a 112k -movflags +faststart "$OUT/kouki.mp4"
# BGM：ロゴ直後の音楽パート 20 秒（1:05〜1:25）
ffmpeg -v error -y -ss 65 -t 20 -i "$SRC" -vn -af "afade=t=in:d=0.6,afade=t=out:st=19.2:d=0.8" -c:a libmp3lame -b:a 160k "$OUT/bgm.mp3"

echo "done: $OUT"
ls -la "$OUT"

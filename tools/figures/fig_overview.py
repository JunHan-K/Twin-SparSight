"""Fig. 1 (training and Sparse Defect Replay) and Fig. 3 (Twin-Track SparSight Inference), from real VISION data.

  python tools/figures/fig1_data.py --step train|replay|infer, then fig1_model_data.py  # once: real crops / maps -> fig1_data/*.npz
  python tools/figures/fig_overview.py --out outputs/paper/figures  # -> fig1_training.pdf, fig2_inference.pdf (Figs. 1, 3)

Fig. 1 (a) global view and native crop -> one shared MiT-B0 segmenter; stage-head targets (s1,2 small defects, s3,4 all
       defects), size-aware supervision, gated stage-head fusion (Eq. 1), total loss (Eq. 3).
       (b) 1. native false positives of the fused model on three training images (9 / 13 / 20 FPs, replay mining record
       data/replay/vision/vision_ours_stage1.json); 2. small-defect crops and the random background crops that the record drew
       for the most confused image (not at its false-positive locations); replay batch.
Fig. 3 Global Sight Track (p_L, candidates, binary support M) and Native Sight Track (native crops of the candidates,
       p_S) of the same network; precision mode merges by Eq. (4), recall mode by the maximum; final prediction.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sds.utils import resolve  # noqa: E402
from tools.figures.fig1_ids import CONFUSED, TRAIN_ID  # noqa: E402
from tools.figures.fig1_framework import (ALL, DATA, GT, INK, LOW, MUTED, NAT, NETC, REP, SIZE, blend,  # noqa: E402
                                          centre, clipped_box, contour, heat, img, net, overlay, seg,
                                          wblend)

TITLE, SUB, LAB, SM = 8.8, 7.3, 7.6, 7.1  # printed at full text width: >= 7 pt
BG = "#1f8a7a"  # random background crops
TINT = {"a": ("#eef4fb", "#9db9dd"), "b": ("#fdf3e8", "#e9b98a"), "inf": ("#f6f3fc", "#b9a5df"), "r": ("#f6f7f9", "#c3c9d2"), "n": ("#f6f7f9", "#c3c9d2"),
        "L": ("#e8f0fa", "#8fb0dc"), "S": ("#f0eafa", "#b39ddf"), "why": ("#fbf9fe", "#b9a5df"),
        "box": ("white", "#c8c8c8")}
REPLAY = "data/replay/vision/vision_ours_stage1.json"


def rbox(ax, x, y, w, h, fc="white", ec=INK, lw=0.7, ls="-", r=None, z=1):
    """Plain square-cornered box (r is accepted for call compatibility and ignored)."""
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def panel(ax, x, y, w, h, title, sub, tint, ts=TITLE, r=None):
    """Panel: square corners, white fill. Top-level panels (a)/(b) of Fig. 1 ("n", "r") have no frame; inner boxes keep
    a thin grey outline."""
    top = tint in ("a", "b", "r", "n", "inf", "why")
    if not (top and tint in ("n", "r")):
        ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=TINT[tint][1], lw=0.8, zorder=0 if top else 1))
    if title:  # unframed panels: title raised to the canvas top, leaving a gap above the content below it
        ax.text(x + 0.07, y + h + (0.0 if top and tint in ("n", "r") else -0.05), title, ha="left", va="top", fontsize=ts, weight="bold", color=INK, zorder=9)
    if sub:
        ax.text(x + 0.07, y + h - 0.22, sub, ha="left", va="top", fontsize=SUB, style="italic", color=MUTED, zorder=9)


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def load(row_id):
    cat, split, n = row_id.rsplit("_", 2)
    im = np.asarray(Image.open(resolve(f"data/VISION/{cat}/{split}/{n}.jpg")).convert("RGB"))
    return im


def crop(im, cy, cx, c=384):
    H, W = im.shape[:2]
    y0, x0 = int(np.clip(round(cy - c / 2), 0, H - c)), int(np.clip(round(cx - c / 2), 0, W - c))
    return im[y0:y0 + c, x0:x0 + c]


def stack(ax, ims, x, y, box, ec, d=0.04, lw=0.8, gts=None, dash=None, g=0.13):
    """Overlapping stack inside a box x box square: the first image in front (bottom right), the next ones behind it
    (offset d), then a diagonal ellipsis over a gap g and the last image at the back (top left), so the stack reads as
    'many'. Returns the right edge."""
    n = len(ims)
    offs = [j * d for j in range(n - 1)] + [(n - 2) * d + g]
    s_ = box - offs[-1]
    for j in reversed(range(n)):
        xj, yj = x + offs[-1] - offs[j], y + offs[j]
        img(ax, ims[j], xj, yj, s_, s_, ec=None, z=3 + n - j)
        ax.add_patch(Rectangle((xj, yj), s_, s_, fc="none", ec=ec, lw=lw, zorder=4 + n - j,
                               **((dash or {}) if j == 0 else {})))
        if gts is not None:
            contour(ax, gts[j], xj, yj, s_, s_, c=GT, lw=0.5, z=4 + n - j)
    # ellipsis between the last two cards, along the diagonal just outside their top-right corners
    c0 = (n - 2) * d
    for t in (0.28, 0.5, 0.72):  # dots on the line joining the top-right corners of the last two cards
        o = c0 + t * (offs[-1] - c0)
        ax.plot(x + offs[-1] - o + s_, y + o + s_, "o", ms=1.5, mew=0, color=INK, zorder=10)
    return x + box


def thumbs(ax, ims, x, y, s, gap, ec, lw=0.8):
    for i, a in enumerate(ims):
        img(ax, a, x + i * (s + gap), y, s, s, ec=ec, lw=lw)
    return x + len(ims) * (s + gap) - gap


# ============================================================================ Fig. 1
GATE = "#7cb518"  # all defects / gate branch (deep stages s3, s4)
SDARK, GDARK = "#c2620c", "#5a8a12"  # darker text shades of SIZE / GATE for the s1-s4 labels


def label(ax, x, y, t, c=INK, size=None, **kw):
    return ax.text(x, y, t, fontsize=size or SM, color=c, **kw)


def trap(ax, x, y, w, h0, h1, fc="#e9edf5", ec=NETC, lw=0.7, z=4):
    """Trapezoid from height h0 (left) to h1 (right), centred on y."""
    from matplotlib.patches import Polygon
    ax.add_patch(Polygon([(x, y - h0 / 2), (x + w, y - h1 / 2), (x + w, y + h1 / 2), (x, y + h0 / 2)], closed=True,
                         fc=fc, ec=ec, lw=lw, zorder=z))


def tbox(ax, x, y, w, h, t, c, fc="white", size=None):
    rbox(ax, x, y, w, h, fc=fc, ec=c, lw=0.8, r=0.03, z=5)
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=size or SM, color=INK, zorder=6)


def circ(ax, x, y, r, t):
    from matplotlib.patches import Circle
    ax.add_patch(Circle((x, y), r, fc="white", ec=INK, lw=0.8, zorder=6))
    # the operator is drawn as strokes, not a glyph, so it sits exactly at the circle centre
    d = 0.55 * r if t == "+" else 0.40 * r
    pairs = [((-d, 0), (d, 0)), ((0, -d), (0, d))] if t == "+" else [((-d, -d), (d, d)), ((-d, d), (d, -d))]
    for (x0, y0), (x1, y1) in pairs:
        ax.plot([x + x0, x + x1], [y + y0, y + y1], color=INK, lw=0.8, solid_capstyle="butt", zorder=7)


def texture(im, e):
    """Mean local gradient of a 384^2 crop (fine surface texture, not one large dark/bright step)."""
    g = crop(im, e["cy"], e["cx"]).astype(np.float32).mean(2)[::2, ::2]
    return float(np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean())


def sig(a):
    return 1 / (1 + np.exp(-a))


def draw_training(T, Mo, rep, out):
    W, H = 7.16, 2.25
    fig, ax = canvas(W, H)
    AX1 = 4.28
    panel(ax, 0.03, 0.03, AX1 - 0.03, H - 0.06, "(a) Twin-View SparSight Training", "", "n")
    nb = T["native_box"]
    full_t = load(TRAIN_ID)
    # the small-defect window used for every map of (a): 128 x 128 px of the native crop, centred on TRAIN_COMP
    gy_, gx_ = T["win_c"][0] / 4, T["win_c"][1] / 4
    Wn = 32
    wy0, wx0 = (int(np.clip(round(v - Wn / 2), 0, 96 - Wn)) for v in (gy_, gx_))
    oy, ox = nb[0] + wy0 * 4, nb[1] + wx0 * 4  # window origin in the original image
    ey = 1.64  # encoder axis; the global view is centred on it, so its arrow runs straight into s1
    # ---- global view: whole image and the window as the 1024^2 letterbox sees it (upsampled, blurred)
    ins, ix_ = 0.40, 0.80
    gw = 0.62 if T["whole"].shape[0] < 0.8 * T["whole"].shape[1] else 0.50  # square (Lens) images: smaller, clear of the native label
    gh = gw * T["whole"].shape[0] / T["whole"].shape[1]
    gy = ey - gh / 2 + (0.05 if gw < 0.6 else 0.0)  # square images: raised, leaving room for the native label below
    img(ax, T["whole"], 0.10, gy, gw, gh, ec=LOW, lw=0.9)
    label(ax, 0.10, gy + gh + 0.02, "Global view ($1024^2$)", LOW, size=SM + 0.2, weight="bold", va="bottom")
    sx = gw / nb[3]
    bx, by, bs = 0.10 + ox * sx, gy + gh - (oy + 128) * sx, 128 * sx
    ax.add_patch(Rectangle((bx, by), bs, bs, fc="none", ec=LOW, lw=0.8, zorder=6))
    s1024 = 1024 / max(full_t.shape[:2])
    low = np.asarray(Image.fromarray(full_t).resize((round(full_t.shape[1] * s1024), round(full_t.shape[0] * s1024)),
                                                    Image.BILINEAR))
    q = round(128 * s1024)
    gpatch = np.asarray(Image.fromarray(low[round(oy * s1024):round(oy * s1024) + q,
                                            round(ox * s1024):round(ox * s1024) + q]).resize((128, 128), Image.BILINEAR))
    giy = ey - ins / 2
    img(ax, gpatch, ix_, giy, ins, ins, ec=LOW, lw=0.9)
    for yy in (by, by + bs):
        ax.plot([bx + bs, ix_], [yy, giy + (yy - by) / bs * ins], color=LOW, lw=0.5, ls="--", zorder=5)
    # ---- native view: a stack of native crops and the same window at native resolution
    niy, cs_ = 0.80, 0.34
    label(ax, 0.10, niy + 0.09 + cs_ + 0.02, "Native view ($384^2$ crops)", NAT, size=SM + 0.2, weight="bold", va="bottom")
    offs = ((-300, 420), (180, -360), (0, 0))
    for j, (dy, dx) in enumerate(offs):
        yy0 = int(np.clip(nb[0] + dy, 0, full_t.shape[0] - 384))
        xx0 = int(np.clip(nb[1] + dx, 0, full_t.shape[1] - 384))
        img(ax, full_t[yy0:yy0 + 384, xx0:xx0 + 384], 0.10 + j * 0.045, niy + 0.09 - j * 0.045, cs_, cs_, ec=NAT,
            lw=0.8, z=3 + j)
    fx0, fy0 = 0.10 + 2 * 0.045, niy + 0.09 - 2 * 0.045  # front crop = the native crop of the maps
    fbx, fby, fbs = fx0 + wx0 * 4 / 384 * cs_, fy0 + cs_ - (wy0 * 4 + 128) / 384 * cs_, 128 / 384 * cs_
    ax.add_patch(Rectangle((fbx, fby), fbs, fbs, fc="none", ec=NAT, lw=0.8, zorder=8))
    nwin = T["native"][wy0 * 4:wy0 * 4 + 128, wx0 * 4:wx0 * 4 + 128]
    img(ax, nwin, ix_, niy, ins, ins, ec=NAT, lw=0.9)
    contour(ax, T["native_small"][wy0 * 4:wy0 * 4 + 128, wx0 * 4:wx0 * 4 + 128], ix_, niy, ins, ins, c=GT, lw=0.6)
    for yy in (fby, fby + fbs):
        ax.plot([fbx + fbs, ix_], [yy, niy + (yy - fby) / fbs * ins], color=NAT, lw=0.5, ls="--", zorder=7)
    # ---- shared segmenter: four encoder stages, decoder, main logit z
    SX0, SX1, SY0, SY1 = 1.36, AX1 - 0.07, 1.34, 2.06
    panel(ax, SX0, SY0, SX1 - SX0, SY1 - SY0, "", "", "box", r=0.04)
    label(ax, SX0 + 0.07, SY1 - 0.04, "Shared segmenter (MiT-B0)", INK, size=SM + 0.3, weight="bold", va="top")
    hs = [0.40, 0.34, 0.28, 0.23]
    scx = [1.66 + 0.36 * i for i in range(4)]
    for i, (x, h) in enumerate(zip(scx, hs)):
        trap(ax, x - 0.11, ey, 0.22, h, h * 0.85)
        label(ax, x, ey, rf"$\mathbfit{{s}}_{{\mathbf{{{i + 1}}}}}$", SDARK if i < 2 else GDARK, size=LAB + 0.6, ha="center",
              va="center", zorder=5)
    dx0 = scx[3] + 0.26
    trap(ax, dx0, ey, 0.22, 0.22, 0.38)
    label(ax, dx0 + 0.11, ey - 0.21, "decoder", MUTED, size=7.1, ha="center", va="top")
    seg(ax, [(scx[3] + 0.11, ey), (dx0 - 0.01, ey)], c=NETC, lw=0.8)
    # the all-MLP decoder fuses the features of all four stages: s1-s3 join s4 on a bus above the encoder
    yb = ey + hs[0] / 2 + 0.035
    for x, h in zip(scx[:3], hs[:3]):
        ax.plot([x, x], [ey + h / 2, yb], color=NETC, lw=0.6, zorder=4)
    ax.plot([scx[0], dx0 + 0.11], [yb, yb], color=NETC, lw=0.6, zorder=4)
    seg(ax, [(dx0 + 0.11, yb), (dx0 + 0.11, ey + 0.155)], c=NETC, lw=0.6)
    zcx = dx0 + 0.42
    seg(ax, [(dx0 + 0.22, ey), (zcx - 0.09, ey)], c=NETC, lw=0.8)
    label(ax, zcx, ey, "$z$", INK, size=LAB + 1, ha="center", va="center")
    label(ax, zcx + 0.10, ey, "main logit", MUTED, size=7.1, va="center")
    seg(ax, [(ix_ + ins, ey), (scx[0] - 0.12, ey)], c=LOW)  # straight into s1
    yn = ey - 0.12
    seg(ax, [(ix_ + ins, niy + ins / 2), (1.28, niy + ins / 2), (1.28, yn), (scx[0] - 0.12, yn)], c=NAT)
    # ---- gated stage-head fusion with the real stage-head outputs
    FY0, FY1 = 0.08, 1.28
    rbox(ax, SX0, FY0, SX1 - SX0, FY1 - FY0, fc="white", ec="#cfcfcf", lw=0.8, r=0.04, z=1)
    win = lambda a: a[wy0:wy0 + Wn, wx0:wx0 + Wn]  # noqa: E731
    small_g = T["native_small"][wy0 * 4:(wy0 + Wn) * 4, wx0 * 4:(wx0 + Wn) * 4]
    ov = lambda key: blend(nwin, np.kron(sig(win(Mo[key])), np.ones((4, 4))), gamma=0.8)  # noqa: E731
    ts, ty = 0.30, 0.82
    for i, (cx, key) in enumerate(zip(scx, ["z1", "z2", "z3", "z4"])):
        c = SIZE if i < 2 else GATE
        img(ax, ov(key), cx - ts / 2, ty, ts, ts, ec=c, lw=0.8)
        seg(ax, [(cx, ey - hs[i] / 2), (cx, ty + ts + 0.02)], c=NETC, lw=0.7)
    ca, cg = (scx[0] + scx[1]) / 2, (scx[2] + scx[3]) / 2
    by_, bh_ = 0.40, 0.28
    for cc, w_, t1, t2, c in ((ca, 0.70, "softplus$(a)$", "$a(z,z_1,z_2,d_1,d_2)$", SIZE),
                              (cg, 0.62, "$\\sigma(g)$", "$g(z,z_3,z_4)$", GATE)):
        rbox(ax, cc - w_ / 2, by_, w_, bh_, fc="white", ec=c, lw=0.9, r=0.03, z=5)
        label(ax, cc, by_ + bh_ - 0.03, t1, INK, ha="center", va="top", zorder=6)
        label(ax, cc, by_ + 0.03, t2, MUTED, size=7.1, ha="center", va="bottom", zorder=6)
        for cx in ((scx[0], scx[1]) if c == SIZE else (scx[2], scx[3])):
            seg(ax, [(cx, ty), (cx, by_ + bh_ + 0.01)], c=NETC, lw=0.7)
    ay = by_ + bh_ / 2
    mx = cg + 0.31 + 0.17
    circ(ax, mx, ay, 0.06, "x")
    seg(ax, [(cg + 0.31, ay), (mx - 0.065, ay)], c=NETC, lw=0.7)
    seg(ax, [(ca, by_), (ca, by_ - 0.09), (mx, by_ - 0.09), (mx, ay - 0.065)], c=NETC, lw=0.7)
    circ(ax, zcx, ay, 0.06, "+")
    seg(ax, [(mx + 0.06, ay), (zcx - 0.065, ay)], c=NETC, lw=0.7)
    seg(ax, [(zcx, ey - 0.08), (zcx, ay + 0.063)], c=NETC, lw=0.7)
    ps_ = 0.42
    px_ = zcx + 0.16
    py_ = ay - 0.22
    img(ax, ov("zhat"), px_, py_, ps_, ps_, ec=INK, lw=0.8)
    contour(ax, small_g, px_, py_, ps_, ps_, c=GT, lw=0.5)
    seg(ax, [(zcx + 0.06, ay), (px_ - 0.01, ay)], c=NETC, lw=0.7)
    label(ax, px_ + ps_ / 2, py_ + ps_ + 0.02, r"$p=\sigma(\hat z)$", INK, ha="center", va="bottom")
    label(ax, zcx + 0.07, FY1 - 0.04, "Gated\nstage-head\nfusion", INK, size=SM + 0.2, weight="bold", ha="left",
          va="top", linespacing=1.25)
    # ---- size-aware supervision
    rbox(ax, 0.08, 0.08, 1.22, 0.58, fc="white", ec="#cfcfcf", lw=0.8, r=0.04, z=1)
    label(ax, 0.14, 0.62, "Size-aware supervision", INK, size=SM + 0.2, weight="bold", va="top")
    label(ax, 0.14, 0.50, "(global view only)", MUTED, size=SM, va="top")
    label(ax, 0.14, 0.39, r"$\mathbfit{s}_{\mathbf{1,2}}$: small defects", SIZE, size=SM, va="top")
    label(ax, 0.14, 0.29, r"$\mathbfit{s}_{\mathbf{3,4}}$: all defects", GATE, size=SM, va="top")
    label(ax, 0.14, 0.19, "main BCE: $1\\leq w(a)\\leq 5$", INK, size=SM, va="top")

    # ------------------------------------------------------------- (b) Sparse Defect Replay
    def st(a):  # display only: grey levels stretched to the 1-99.5 percentiles (VISION images are grey, low contrast)
        g = a.astype(np.float32)
        lo, hi = np.percentile(g, [1, 99.5])
        return np.clip((g - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    BX = AX1 + 0.06
    BW = W - 0.03 - BX
    panel(ax, BX, 0.03, BW, H - 0.06, "(b) Sparse Defect Replay", "", "r")
    fp = {k_: [e for e in rep["bg"]["native_fp"] if e["id"] == k_] for k_ in CONFUSED}
    rnd_all = {k_: [e for e in rep["bg"]["random"] if e["id"] == k_] for k_ in CONFUSED}
    BGC = "#8c510a"  # sampled random background crops (brown, dashed, on a white halo: visible on grey images)
    DASH = dict(ls=(0, (3.0, 1.6)), joinstyle="miter", capstyle="butt")
    ix0, iw = BX + 0.08, BW - 0.16
    def box(y, h, title):
        rbox(ax, ix0, y, iw, h, fc="white", ec="#cfcfcf", lw=0.7, r=0.03, z=1)
        label(ax, ix0 + 0.06, y + h - 0.04, title, INK, size=SM + 0.2, weight="bold", va="top")
    # ---- 1. native false positives -> as many random background crops
    s1y, s1h = 1.05, 1.02  # taller step 1: room around the two legend rows; shorter arrow to step 2
    box(s1y, s1h, "1. Native FPs per image")
    tw = 0.76
    gap = (iw - 0.12 - 3 * tw) / 2
    th = tw * 0.70
    iy1 = s1y + 0.18
    x = ix0 + 0.06
    im3 = load(CONFUSED[2])
    shown = None
    for i, k_ in enumerate(CONFUSED):
        full_ = load(k_) if i < 2 else im3
        sc = tw / full_.shape[1]
        ch = int(th / sc)
        y_off = (full_.shape[0] - ch) // 2
        img(ax, st(full_[y_off:y_off + ch:4, ::4]), x, iy1, tw, th)
        for e in fp[k_]:
            yy = e["cy"] - y_off
            if 0.03 * ch <= yy <= 0.97 * ch:
                ax.add_patch(Rectangle((x + e["cx"] * sc - 0.022, iy1 + th - yy * sc - 0.022), 0.044, 0.044,
                                       fc="none", ec=REP, lw=0.8, zorder=6))
        # every background crop the replay drew from this image (as many as its native FPs), on a white halo
        for e in rnd_all[k_]:
            yy = e["cy"] - y_off
            if not 0.03 * ch <= yy <= 0.97 * ch:
                continue
            xy = (x + e["cx"] * sc - 192 * sc, iy1 + th - yy * sc - 192 * sc)
            clip = Rectangle((x, iy1), tw, th, transform=ax.transData)  # crops at the image border: cut at the thumbnail
            for kw in (dict(ec="white", lw=1.8, zorder=6.9, joinstyle="miter"), dict(ec=BGC, lw=1.1, zorder=7, **DASH)):
                ax.add_patch(Rectangle(xy, 384 * sc, 384 * sc, fc="none", **kw)).set_clip_path(clip)
        if i == 2:  # the replay-batch example below: the most textured crop fully inside the shown band
            inside = [e for e in rnd_all[k_] if y_off + 192 <= e["cy"] <= y_off + ch - 192
                      and 192 <= e["cx"] <= full_.shape[1] - 192]
            shown = max(inside, key=lambda e: texture(full_, e)) if inside else rnd_all[k_][0]
            # legend on the baseline of the step title; the icon spans baseline .. cap height (measured on an "H"),
            # so icon, text and title line up (descenders and the subscript no longer shift the icon down)
            rend = fig.canvas.get_renderer()
            ref = ax.text(ix0 + 0.06, s1y + s1h - 0.04, "H", fontsize=SM + 0.2, weight="bold", va="top", alpha=0)
            hb = ref.get_window_extent(renderer=rend).transformed(ax.transData.inverted())
            ref.remove()
            ref = ax.text(0, 1.0, "H", fontsize=SM + 0.2, weight="bold", va="baseline", alpha=0)  # text box below baseline
            d = 1.0 - ref.get_window_extent(renderer=rend).transformed(ax.transData.inverted()).y0
            ref.remove()
            base, cap = hb.y0 + d, 0.68 * 7.1 / 72  # title baseline; cap height of the 7.1 pt legend text
            # two legend rows, left-aligned in one column ending at the box edge: red = native FPs (only counted),
            # brown = the background crops actually replayed (as many as N_FP, at random locations)
            items = [("native FP (counted)", REP, dict(ls="-", lw=0.9)),
                     (r"# replayed crops $\propto N_{FP}$", BGC,
                      dict(lw=1.1, ls=(0, (2.0, 1.2)), capstyle="butt"))]
            ik = cap * 1.05
            ws = []
            for t_, c_, _ in items:
                tmp = ax.text(0, 0, t_, fontsize=7.1, alpha=0)
                e_ = tmp.get_window_extent(renderer=rend).transformed(ax.transData.inverted())
                ws.append(e_.x1 - e_.x0)
                tmp.remove()
            xt = ix0 + iw - 0.06 - max(ws)
            for r_, (t_, c_, kw) in enumerate(items):
                yb_ = base - r_ * 0.115
                label(ax, xt, yb_, t_, c_, size=7.1, va="baseline")
                ax.add_patch(Rectangle((xt - 0.04 - ik, yb_ - 0.002), ik, ik, fc="none", ec=c_, zorder=7,
                                       joinstyle="miter", **kw))
        n = len(fp[k_])
        label(ax, x + tw / 2, iy1 - 0.045, f"$N_{{FP}}={n}$", REP if i == 2 else INK, ha="center", va="top")
        x += tw + gap
    # ---- 2. replay batch: small-defect crops + the sampled background crops -> shared segmenter
    s2y, s2h = 0.06, 0.88
    box(s2y, s2h, "2. Replay batch (half + half)")
    cs = 0.34
    pos = [e for e in rep["pos"] if e["id"].startswith("Lens") and e["id"] != TRAIN_ID][:3]
    pcs = [crop(load(e["id"]), e["cy"], e["cx"]) for e in pos]
    others = [e for e in rnd_all[CONFUSED[2]] if e is not shown]
    others = sorted(others, key=lambda e: -texture(im3, e))
    rcs = [crop(im3, shown["cy"], shown["cx"])] + [crop(im3, e["cy"], e["cx"]) for e in others[:2]]
    sb = 0.52  # bounding square of each stack
    cy2 = s2y + 0.20
    x2 = ix0 + 0.10
    xe1 = stack(ax, [st(c) for c in pcs], x2, cy2, sb, SIZE, lw=1.0)
    label(ax, (x2 + xe1) / 2, cy2 - 0.03, "small defects", SIZE, size=7.1, ha="center", va="top")
    label(ax, xe1 + 0.11, cy2 + sb / 2, "+", INK, size=LAB + 2, ha="center", va="center")
    xb = xe1 + 0.22
    xe2 = stack(ax, [st(c) for c in rcs], xb, cy2, sb, BGC, lw=1.1, dash=DASH)
    label(ax, (xb + xe2) / 2, cy2 - 0.03, "random background", BGC, size=7.1, ha="center", va="top")
    cs = sb
    tz = ix0 + iw - 0.06 - 0.36
    trap(ax, tz, cy2 + cs / 2, 0.36, 0.34, 0.22)
    label(ax, tz + 0.18, cy2 + cs / 2 + 0.17, "shared\nsegmenter", INK, size=7.1, ha="center", va="bottom",
          linespacing=1.0)
    seg(ax, [(xe2 + 0.04, cy2 + cs / 2), (tz - 0.02, cy2 + cs / 2)], c=INK, lw=0.9)
    label(ax, (xe2 + tz) / 2, cy2 + cs / 2 + 0.03, "every 3\nwhole-image\nbatches", INK, size=7.3, ha="center", va="bottom",
          linespacing=1.0)
    seg(ax, [(ix0 + iw / 2, s1y - 0.005), (ix0 + iw / 2, s2y + s2h + 0.01)], c=INK, lw=0.9)
    save(fig, out, "fig1_training")


# ============================================================================ Fig. 2
def draw_inference(I, X, out):
    """Precision mode (top) and recall mode (bottom) of Twin-Track SparSight Inference on Lens_val_000100."""
    W, H = 7.16, 2.74
    fig, ax = canvas(W, H)
    full = X["full"].astype(np.uint8)
    G8 = X["g"] > 0

    def enh(rgb):
        """Display only: grey levels stretched to the 1-99.5 percentiles (the Lens images are almost white)."""
        g = rgb.astype(np.float32).mean(2)
        lo, hi = np.percentile(g, [1, 99.5])
        g = np.clip((g - lo) / max(hi - lo, 1), 0, 1)
        return np.repeat(g[..., None], 3, 2)

    def dark(rgb, p, grow=0):
        p = np.clip(p.astype(np.float32), 0, 1)
        if grow:
            p = ndimage.maximum_filter(p, grow)
        g = enh(rgb) * 0.35
        a = np.clip(p * 2.0, 0, 0.95)[..., None]
        return np.clip(g * (1 - a) + heat(p, 0.6) * a, 0, 1)
    pmap = lambda p: dark(full, p, 7)  # noqa: E731
    LW = 1.0
    from matplotlib.patches import Circle
    # ---- input -> shared segmenter -> Global Sight (L)
    cy, s0 = 1.22, 0.58
    AR, TW, TS = 0.14, 0.48, 0.32  # arrow length, width of the shared network icon, of its re-uses
    img(ax, enh(full), 0.06, cy - s0 / 2, s0, s0)
    contour(ax, G8, 0.06, cy - s0 / 2, s0, s0, c=GT, lw=0.4)
    label(ax, 0.06 + s0 / 2, cy + s0 / 2 + 0.03, "input $x$", INK, size=LAB, ha="center", va="bottom")
    tx_ = 0.06 + s0 + AR
    trap(ax, tx_, cy, TW, 0.44, 0.28)
    label(ax, tx_ + TW / 2, cy, r"$f_\theta$", INK, size=LAB + 2, ha="center", va="center", zorder=6)
    label(ax, tx_ + TW / 2, cy - 0.25, "MiT-B0,\n$1024^2$ input", MUTED, size=7.1, ha="center", va="top",
          linespacing=1.0)
    seg(ax, [(0.06 + s0, cy), (tx_ - 0.02, cy)], c=INK, lw=LW)
    pLx = tx_ + TW + AR
    img(ax, pmap(X["pL"]), pLx, cy - s0 / 2, s0, s0, ec=LOW, lw=0.9)
    label(ax, pLx + s0 / 2, cy + s0 / 2 + 0.03, "Global Sight $p_L$", LOW, size=LAB, ha="center", va="bottom")
    seg(ax, [(tx_ + TW, cy), (pLx - 0.02, cy)], c=INK, lw=LW)
    PX0, PX1 = pLx + s0 + 0.16, W - 0.04
    fs, zg_ = 0.42, 0.06  # final prediction and its zoom
    fx = PX1 - 0.04 - 2 * fs - zg_
    wy, wx, Z = (int(v) for v in X["win"])
    sc8 = fs / full.shape[1]

    def final(p, rc, name):
        y = rc - fs / 2
        img(ax, pmap(p), fx, y, fs, fs, ec=INK, lw=0.9)
        bx_, by_ = fx + wx * sc8, y + fs - (wy + Z) * sc8
        ax.add_patch(Rectangle((bx_, by_), Z * sc8, Z * sc8, fc="none", ec="white", lw=1.0, zorder=7))
        zx = fx + fs + zg_
        img(ax, dark(full[wy:wy + Z, wx:wx + Z], p[wy:wy + Z, wx:wx + Z], 3), zx, y, fs, fs, ec=INK, lw=1.0,
            interp="nearest")
        contour(ax, G8[wy:wy + Z, wx:wx + Z], zx, y, fs, fs, c=GT, lw=0.6)
        label(ax, fx, y + fs + 0.03, name, INK, size=SM + 0.2, va="bottom")

    c1, cs1 = PX0 + 0.10, 0.64
    cs = 0.50  # bounding square of each stack
    c2 = c1 + cs1 + AR + 0.06
    sc = cs1 / full.shape[1]
    grey = full.astype(np.float32).mean(2)

    def locate(a384, centres):
        """Where a shown 384^2 crop lies in the 1/8-scale image: best match among the given centres (+-6 px)."""
        q = a384.astype(np.float32).mean(2).reshape(48, 8, 48, 8).mean((1, 3))
        best = None
        for cx_, cy_ in centres:
            for dy in range(-6, 7):
                for dx in range(-6, 7):
                    y0 = int(np.clip(round(cy_) - 24 + dy, 0, grey.shape[0] - 48))
                    x0 = int(np.clip(round(cx_) - 24 + dx, 0, grey.shape[1] - 48))
                    e = float(((grey[y0:y0 + 48, x0:x0 + 48] - q) ** 2).mean())
                    if best is None or e < best[0]:
                        best = (e, x0, y0)
        return best[1], best[2]

    def leader(x0, y0, iy, front):
        """Dashed lines from a crop's place in the map (top-left x0, y0 at 1/8 scale) to the front card of its stack."""
        bx_, by_, bs_ = c1 + x0 * sc, iy + cs1 - (y0 + 48) * sc, 48 * sc
        ax.add_patch(Rectangle((bx_, by_), bs_, bs_, fc="none", ec=NAT, lw=1.2, zorder=8))
        fx_, fy_, fs_ = front
        for yy, ty_ in ((by_ + bs_, fy_ + fs_), (by_, fy_)):
            ax.plot([bx_ + bs_, fx_], [yy, ty_], color=NAT, lw=0.5, ls="--", zorder=2)

    def front_card(x, rc):
        n, d, g = 3, 0.04, 0.13
        o = (n - 2) * d + g
        return x + o, rc - cs / 2, cs - o

    def crops(x, rc, ims, ps, gs, with_p):
        return stack(ax, [dark(a_, p_, 9) if with_p else enh(a_) for a_, p_ in zip(ims, ps)], x, rc - cs / 2, cs, NAT,
                     gts=gs)

    def row(rc, ty, ims, ps, gs, title2, title3, mb):
        """map | crops -> f_theta -> p_S -> merge box -> p, centred on the row centre rc; returns the box centre x."""
        xe = crops(c2, rc, ims, ps, gs, False)
        if title2:
            label(ax, c2, ty, title2, INK, size=SM + 0.2, weight="bold", va="top")
        t2 = xe + AR
        trap(ax, t2, rc, TS, 0.30, 0.20)
        label(ax, t2 + TS / 2, rc, r"$f_\theta$", INK, size=LAB + 1, ha="center", va="center", zorder=6)
        seg(ax, [(xe, rc), (t2 - 0.02, rc)], c=INK, lw=LW)
        c3 = t2 + TS + AR
        xe3 = crops(c3, rc, ims, ps, gs, True)
        label(ax, c3, ty, title3, INK, size=SM + 0.2, weight="bold", va="top")
        seg(ax, [(t2 + TS, rc), (c3 - 0.02, rc)], c=INK, lw=LW)
        mgx = xe3 + AR
        mgw = fx - AR - mgx
        rbox(ax, mgx, rc + mb[0], mgw, mb[1] - mb[0], fc="white", ec="#8a8f98", lw=0.9, z=5)
        seg(ax, [(xe3, rc), (mgx - 0.02, rc)], c=NAT, lw=LW)
        seg(ax, [(mgx + mgw, rc), (fx - 0.02, rc)], c=INK, lw=LW)
        return mgx + mgw / 2, xe3

    # ---- (a) precision mode
    AY0, AY1 = 1.34, H - 0.06
    ax.add_patch(Rectangle((PX0, AY0), PX1 - PX0, AY1 - AY0, fc="white", ec="#b9c0ca", lw=0.8, zorder=0))
    label(ax, PX0 + 0.07, AY1 - 0.04, "(a) Precision mode", INK, size=TITLE, weight="bold", va="top")
    ty = AY1 - 0.24
    rc = ty - 0.16 - cs1 / 2  # row centre
    iy1 = rc - cs1 / 2
    img(ax, pmap(X["pL"]), c1, iy1, cs1, cs1, ec=LOW, lw=0.8)
    kk = full.shape[1] / I["img"].shape[1]
    b = 384 / 8 * sc
    for cx_, cy_, _ in I["cand"]:
        clipped_box(ax, c1 + cx_ * kk * sc - b / 2, iy1 + cs1 - cy_ * kk * sc - b / 2, b, b, c1, iy1, cs1, cs1,
                    ec=NAT, lw=0.7, zorder=7)
    Mm = ndimage.binary_dilation(I["M"] > 0, iterations=6)
    yy, xx = np.mgrid[0:Mm.shape[0], 0:Mm.shape[1]]
    ax.contour(c1 + (xx + 0.5) * cs1 / Mm.shape[1], iy1 + cs1 - (yy + 0.5) * cs1 / Mm.shape[0], Mm.astype(float),
               levels=[0.5], colors="#7fd3ff", linewidths=0.6, linestyles="--", zorder=6)
    label(ax, c1, ty, "1. Candidates", INK, size=SM + 0.2, weight="bold", va="top")
    MB = (-0.24, 0.20)  # merge boxes, relative to the row centre
    nx1, xe3 = row(rc, ty, X["cand_img"], X["cand_p"], X["cand_g"], "2. Native crops of $x$", "3. Native Sight $p_S$", MB)
    label(ax, nx1, rc + MB[1] - 0.04, "4. Support-aware merge", INK, size=SM, weight="bold", ha="center", va="top",
          zorder=6)
    label(ax, nx1, rc - 0.03, r"$p=\max(p_L,\ w\,p_S)$", INK, size=SM, ha="center", va="center", zorder=6)
    label(ax, nx1, rc - 0.15, r"$w$: 1 in $M$, 0.5 outside", INK, size=SM, ha="center", va="center", zorder=6)
    x0, y0 = locate(X["cand_img"][0], [(cx_ * kk, cy_ * kk) for cx_, cy_, _ in I["cand"]])
    leader(x0, y0, iy1, front_card(c2, rc))
    # global support M = dilated (p_L > tau), from the whole of p_L: it branches off the p_L path left of the
    # candidate map and runs along the free band under the stacks into the max node
    ym = AY0 + 0.10
    xm0, xm1 = PX0 - 0.07, nx1 - 0.30
    seg(ax, [(xm0, ym), (xm1, ym), (xm1, rc + MB[0] - 0.01)], c=LOW, lw=LW)
    ax.add_patch(Circle((xm0, ym), 0.018, fc=LOW, ec="none", zorder=6))
    label(ax, (c1 + xm1) / 2, ym + 0.02, r"global support $M$ = dilated $(p_L>\tau)$", LOW,
          ha="center", va="bottom")
    final(X["p_prec"], rc, "$p$")
    # ---- (b) recall mode
    BY0, BY1 = 0.06, 1.10
    ax.add_patch(Rectangle((PX0, BY0), PX1 - PX0, BY1 - BY0, fc="white", ec="#b9c0ca", lw=0.8, zorder=0))
    label(ax, PX0 + 0.07, BY1 - 0.04, "(b) Recall mode", INK, size=TITLE, weight="bold", va="top")
    ty2 = BY1 - 0.22
    rc2 = BY0 + 0.04 + cs1 / 2
    iy2 = rc2 - cs1 / 2
    img(ax, enh(full), c1, iy2, cs1, cs1)
    t = 384 / 8 * sc
    k = 1
    while k * t < cs1:
        ax.plot([c1 + k * t] * 2, [iy2, iy2 + cs1], color=NAT, lw=0.4, zorder=6)
        ax.plot([c1, c1 + cs1], [iy2 + cs1 - k * t] * 2, color=NAT, lw=0.4, zorder=6)
        k += 1
    label(ax, c1, ty2, "1. Dense native tiling (all $384^2$ tiles)", INK, size=SM + 0.2, weight="bold", va="top")
    RB = (-0.17, 0.17)
    nx2, _ = row(rc2, ty2, X["tile_img"], X["tile_p"], X["tile_g"], None, "2. Native Sight $p_S$", RB)
    label(ax, nx2, rc2 + RB[1] - 0.04, "3. Max merge", INK, size=SM, weight="bold", ha="center", va="top", zorder=6)
    label(ax, nx2, rc2 - 0.06, r"$p=\max(p_L,\ p_S)$", INK, size=SM, ha="center", va="center", zorder=6)
    tiles = [(48 * c + 24, 48 * r + 24) for r in range(grey.shape[0] // 48) for c in range(grey.shape[1] // 48)]
    x0, y0 = locate(X["tile_img"][0], tiles)
    leader(x0, y0, iy2, front_card(c2, rc2))
    final(X["p_rec"], rc2, "$p$")
    # ---- routing
    seg(ax, [(pLx + s0, cy + 0.22), (PX0 - 0.07, cy + 0.22), (PX0 - 0.07, rc), (c1 - 0.02, rc)], c=LOW, lw=LW)
    seg(ax, [(0.06 + s0 / 2, cy - s0 / 2), (0.06 + s0 / 2, rc2), (c1 - 0.02, rc2)], c=NAT, lw=LW)
    busy = (AY0 + BY1) / 2
    bx2 = nx1  # p_L into both merge boxes (same x in both modes)
    ax.plot([pLx + s0, bx2], [busy, busy], color=LOW, lw=LW, zorder=4)  # p_L straight to the right
    seg(ax, [(bx2, busy), (bx2, rc2 + RB[1] + 0.01)], c=LOW, lw=LW)
    seg(ax, [(bx2, busy), (bx2, rc + MB[0] - 0.01)], c=LOW, lw=LW)
    label(ax, bx2 + 0.03, busy + 0.02, "$p_L$", LOW, size=SM, va="bottom")
    save(fig, out, "fig2_inference")


def save(fig, out, name):
    out = resolve(out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    print("saved", out / f"{name}.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/paper/figures")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 7.2})
    draw_training(np.load(resolve(DATA) / "train.npz"), np.load(resolve(DATA) / "model.npz"),
                  json.load(open(resolve(REPLAY))), a.out)
    draw_inference(np.load(resolve(DATA) / "infer.npz"), np.load(resolve(DATA) / "infer2.npz"), a.out)

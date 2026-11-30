"""Real model outputs for Fig. 1 (final Twin-SparSight model, CPU, a few MiT-B0 passes).

  python tools/figures/fig1_model_data.py        # -> outputs/figures/fig1_data/model.npz

(a) the native crop of fig1_data.py (TRAIN_ID, around its small defect TRAIN_COMP) through the fused model:
    stage-head logits z1-z4, main logit z, evidence softplus(a), gate sigmoid(g), fused logit z_hat (all at 1/4
    resolution, as computed inside SegFormerSDS._forward_fused) and p = sigmoid(z_hat) at input resolution.
(b) native-resolution inference of the mining model (the fused model before replay, whose false positives
    data/replay/vision/vision_ours_stage1.json counts) (non-overlapping 384^2 tiles, border tiles shifted, maximum over overlaps) of the
    three replay-mining images of fig_overview.py, as in tools/evaluate_zoom.py --roi-source tile.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sds.data.dataset import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from sds.models import build_model  # noqa: E402
from sds.utils import load_config, resolve  # noqa: E402
from tools.figures.fig1_data import TRAIN_ID, row  # noqa: E402

EXP = "outputs/vision_ours"
MINE = "outputs/vision_ours_stage1"  # the model whose native false positives were counted (data/replay/vision/vision_ours_stage1.json)
OUT = resolve("outputs/figures/fig1_data")
from tools.figures.fig1_ids import CONFUSED  # noqa: E402


def norm(a):
    return torch.from_numpy(((a.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1))[None]


@torch.no_grad()
def internals(model, x):
    f, stages = model.features(x, return_stages=True)
    z = model.proj(f)
    upz = lambda t: F.interpolate(t, size=z.shape[-2:], mode="bilinear", align_corners=False)  # noqa: E731
    main = model.heads[str(model.dims[-1])](z)
    st = [upz(model.heads[f"s{i + 1}"](s)) for i, s in enumerate(stages)]
    pm = torch.sigmoid(main)
    shallow = [st[0], st[1], (torch.sigmoid(st[0]) - pm).abs(), (torch.sigmoid(st[1]) - pm).abs()]
    add = F.softplus(model.fuse_add(torch.cat([main] + shallow, dim=1)))
    gate = torch.sigmoid(model.fuse_gate(torch.cat([main, st[2], st[3]], dim=1)))
    fused = main + gate * add
    ref = model(x, return_aux=False)["logits"]  # the model's own forward, for a consistency check
    p = torch.sigmoid(F.interpolate(fused, size=x.shape[-2:], mode="bilinear", align_corners=False))
    assert torch.allclose(p, torch.sigmoid(ref), atol=1e-4), "re-computed fusion differs from the model"
    g = lambda t: t[0, 0].numpy()  # noqa: E731
    return dict(z1=g(st[0]), z2=g(st[1]), z3=g(st[2]), z4=g(st[3]), z=g(main), add=g(add), gate=g(gate),
                zhat=g(fused), p=g(p))


@torch.no_grad()
def tiled(model, img, c=384):
    h, w = img.shape[:2]
    out = np.zeros((h, w), np.float32)
    ys = list(range(0, h - c + 1, c)) + ([h - c] if h % c else [])
    xs = list(range(0, w - c + 1, c)) + ([w - c] if w % c else [])
    for y0 in ys:
        for x0 in xs:
            p = torch.sigmoid(model(norm(img[y0:y0 + c, x0:x0 + c]), return_aux=False)["logits"])[0, 0].numpy()
            out[y0:y0 + c, x0:x0 + c] = np.maximum(out[y0:y0 + c, x0:x0 + c], p)
    return out


def main():
    torch.set_num_threads(4)
    cfg = load_config(resolve(EXP) / "config.yaml")
    model = build_model(cfg).eval()
    model.load_state_dict(torch.load(resolve(EXP) / "best.pt", map_location="cpu")["model"])
    T = np.load(OUT / "train.npz")
    ny0, nx0 = T["native_box"][:2]
    r = row(TRAIN_ID)
    img = np.asarray(Image.open(resolve(r["image"])).convert("RGB"))
    crop = img[ny0:ny0 + 384, nx0:nx0 + 384]
    assert np.array_equal(crop, T["native"]), "native crop differs from fig1_data"
    a = internals(model, norm(crop))
    cfg_m = load_config(resolve(MINE) / "config.yaml")
    mine = build_model(cfg_m).eval()
    mine.load_state_dict(torch.load(resolve(MINE) / "best.pt", map_location="cpu")["model"])
    nat = {}
    for k in CONFUSED:
        cat, split, n = k.rsplit("_", 2)
        im = np.asarray(Image.open(resolve(f"data/VISION/{cat}/{split}/{n}.jpg")).convert("RGB"))
        nat[k] = tiled(mine, im)[::4, ::4]
        print(k, "native p>0.5 px:", int((nat[k] > 0.5).sum()))
    np.savez_compressed(OUT / "model.npz", **a, **{f"native_{i}": nat[k] for i, k in enumerate(CONFUSED)})
    print("saved", OUT / "model.npz", {k: v.shape for k, v in a.items()})



def inference_data():
    """Fig. 2: native crops and their p_S at the candidates (precision mode) and at tiles holding a defect (recall mode)
    of the inference example, the three clearest of each; ground truth for outlines; the final precision/recall
    predictions come from the saved predictions of the paper's evaluation."""
    torch.set_num_threads(2)
    cfg = load_config(resolve(EXP) / "config.yaml")
    model = build_model(cfg).eval()
    model.load_state_dict(torch.load(resolve(EXP) / "best.pt", map_location="cpu")["model"])
    I = np.load(OUT / "infer.npz")
    img = np.asarray(Image.open(resolve("data/VISION/Lens/val/000100.jpg")).convert("RGB"))
    gt = np.asarray(Image.open(resolve("data/VISION_masks/Lens/val/000100.png"))) > 0
    gt = gt if gt.ndim == 2 else gt[..., 0]
    H, W = img.shape[:2]
    sc = I["img"].shape[1] / W

    def at(cy, cx, c=384):
        y0, x0 = int(np.clip(cy - c // 2, 0, H - c)), int(np.clip(cx - c // 2, 0, W - c))
        a = img[y0:y0 + c, x0:x0 + c]
        with torch.no_grad():
            p = torch.sigmoid(model(norm(a), return_aux=False)["logits"])[0, 0].numpy()
        return a, p, gt[y0:y0 + c, x0:x0 + c]

    cand = [at(cy / sc + I["y_top"], cx / sc) for cx, cy, _ in I["cand"]]
    cand = sorted(cand, key=lambda t: -float(t[1].max()))[:3]
    hits = [(r, c) for r in range(H // 384) for c in range(W // 384)
            if gt[384 * r:384 * r + 384, 384 * c:384 * c + 384].any()]
    # tiles holding a defect, inside the lens (no dark border), the defect clearly predicted; the most defect pixels first
    grey = img.astype(np.float32).mean(2)
    inside = [(r, c) for r, c in hits if (grey[384 * r:384 * r + 384, 384 * c:384 * c + 384] > 60).mean() > 0.99]
    tiles = [at(384 * r + 192, 384 * c + 192) for r, c in inside]
    tiles = sorted((t for t in tiles if float(t[1][t[2]].max()) > 0.5), key=lambda t: -int(t[2].sum()))[:3]
    pre = "outputs/vision_ours/predictions/test"
    k = 8

    def pool(a):
        a = a[: a.shape[0] // k * k, : a.shape[1] // k * k].astype(np.float32)
        return a.reshape(a.shape[0] // k, k, a.shape[1] // k, k).max((1, 3))
    load_p = lambda name: pool(np.load(resolve(f"{pre}{name}/Lens_val_000100.npz"))["pmain"])  # noqa: E731
    pL, pP, pR, g8 = load_p(""), load_p("_zoom_main_masked_d16_o0.5_t0.02_n32"), load_p("_zoom_tile"), pool(gt)
    # zoom window (Z x Z at 1/8 scale) around a defect that the recall mode finds and the precision mode misses
    from scipy import ndimage
    lab, n = ndimage.label(g8 > 0)
    best, Z = None, 48
    grey = img[::k, ::k][: g8.shape[0], : g8.shape[1]].astype(np.float32).mean(2)
    for i in range(1, n + 1):
        m = lab == i
        cy, cx = ndimage.center_of_mass(m)
        wy, wx = int(np.clip(cy - Z / 2, 0, g8.shape[0] - Z)), int(np.clip(cx - Z / 2, 0, g8.shape[1] - Z))
        if (grey[wy:wy + Z, wx:wx + Z] > 40).mean() < 0.92:  # the window must lie inside the lens
            continue
        gain = float(pR[m].max() - pP[m].max())
        if best is None or gain > best[0]:
            best = (gain, (wy, wx))
    wy, wx = best[1]
    print("zoom window gain (recall - precision):", round(best[0], 3), (wy, wx))
    np.savez_compressed(OUT / "infer2.npz", cand_img=np.stack([t[0] for t in cand]),
                        cand_p=np.stack([t[1] for t in cand]).astype(np.float16), cand_g=np.stack([t[2] for t in cand]),
                        tile_img=np.stack([t[0] for t in tiles]),
                        tile_p=np.stack([t[1] for t in tiles]).astype(np.float16), tile_g=np.stack([t[2] for t in tiles]),
                        pL=pL, p_prec=pP, p_rec=pR, g=g8, win=np.array([wy, wx, Z]),
                        full=img[::k, ::k][: H // k, : W // k])
    print("saved", OUT / "infer2.npz")

if __name__ == "__main__":
    inference_data() if "--infer" in sys.argv else main()

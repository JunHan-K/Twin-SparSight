# Twin-SparSight: Balancing Global Context and Native Detail for Lightweight Sparse Defect Inspection

[![tests](https://github.com/JunHan-K/Twin-SparSight/actions/workflows/tests.yml/badge.svg)](https://github.com/JunHan-K/Twin-SparSight/actions/workflows/tests.yml) [![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Code for the paper accepted at IEEE ICCE 2027 (release `v1.0-icce2027` = the submitted version; `main` follows
the camera-ready version). Camera-ready paper: [`docs/Twin-SparSight_ICCE2027.pdf`](docs/Twin-SparSight_ICCE2027.pdf).

Defects on consumer-electronics parts often cover a few pixels of a multi-megapixel image. Downscaling keeps the
context of the part but can erase such defects; native-resolution inspection keeps them, at a higher cost and with
many false alarms. **Twin-SparSight** learns native detail during training and lets global context guide its
efficient use at inference. **One 3.8M-parameter SegFormer (MiT-B0)** is trained on both views, and the same trained
model offers two operating modes without retraining. Three results on VISION summarize the paper:

- **Global-native asymmetry.** In the global and native tracks of the same trained model, 29% of the small defects
  are found only by the native track, yet 86% of the native-only predictions are false positives.
- **Learning native detail.** Training with native-resolution crops improves small-defect segmentation far more
  than adding such crops at inference alone: with the same precision-mode inference, native-view training raises
  AP<sub>s</sub><sup>3</sup> from 5.0 to 18.2 (details below).
- **Two inference modes, one model.** The same trained model switches between global-guided selective inspection
  (precision mode, no proposal network) and dense native inspection (recall mode) without retraining; the precision
  mode achieves 93% of the recall mode's AP<sub>s</sub><sup>3</sup> at 41% of its compute.

![Twin-View SparSight Training and Sparse Defect Replay](docs/training.png)

**Twin-View SparSight Training** (`configs/<dataset>/ours_stage1.yaml`)
1. *Two views.* After every two batches of downscaled whole images, one batch of 384x384 crops taken at the
   original resolution follows (centred near a defect with probability 0.5).
2. *Size-aware stage supervision* (whole-image batches). Defect pixels of small components get up to 5x more weight
   in the BCE term of the main output. Stage heads on the four encoder stages are trained at the same time (the
   shallow two on small defects only).
3. *Gated stage-head fusion.* A small gate computed from the main logit and the deep-stage head logits (z, z3, z4)
   decides where the shallow heads' small-defect evidence (z1, z2) is added to the main logit; it starts close to the identity and can only raise the score. The fused network is
   used in both inference modes.

**Sparse Defect Replay** (`configs/<dataset>/ours.yaml`): the trained model segments its training images at native
resolution and its false-positive components are counted per image (above 0.5, not touching the ground truth
dilated by 5 px, at most 20 per image); a 20-epoch refinement then inserts one replay batch after
every third whole-image batch. Half of it are native crops of small defects, half are random background crops,
drawn from images in proportion to their false-positive counts (images with many native false positives, not the
false-positive locations themselves).

![Twin-Track SparSight Inference](docs/inference.png)

**Twin-Track SparSight Inference** (`tools/evaluate_zoom.py`): a *Global Sight Track* (L) segments the downscaled
whole image and a *Native Sight Track* (S), the same network, segments native-resolution 384x384 crops.
- *Precision mode* (selective): S re-inspects only the candidate peaks of L (at most 32, about 4 per image), chosen
  from the segmentation map without a proposal network; native evidence outside the support of L is halved.
- *Recall mode* (dense): S tiles the whole image; the result is the maximum of L and S.

## Results

Test splits, mean over 3 seeds, thresholds selected on validation. AP<sub>s</sub>: strict pixel AP of defects below
the 33rd percentile of training component area; AP<sup>3</sup>: 3-pixel boundary-tolerant AP. Full tables (all
competitors, standard deviations) are produced by `tools/paper_tables.py`.

**VISION** (sparse defects; 81% of the defect regions cover < 0.1% of the image)

| Method | Params | GFLOPs | AP | AP<sub>s</sub> | AP<sub>s</sub><sup>3</sup> | AUPRO<sub>s</sub> |
|---|---|---|---|---|---|---|
| SegFormer-B0 | 3.7M | 87 | 86.3 | 1.5 | 3.1 | 83.0 |
| SegFormer-B0, 1536<sup>2</sup> input | 3.7M | 290 | 87.3 | 3.8 | 10.8 | 84.8 |
| U-Net (R34) | 24.4M | 250 | 81.1 | 1.2 | 4.2 | 54.4 |
| SegFormer-B5 | 84.6M | 1120 | **89.2** | 3.9 | 10.0 | 86.0 |
| Mask2Former (Swin-T) | 47.4M | 540 | 88.3 | 2.7 | 5.1 | 81.7 |
| Separate global + native B0 (precision mode) | 7.4M | ~133 | 88.3 | 2.4 | 5.5 | 86.6 |
| **Twin-SparSight, precision mode** | 3.8M | 128 | 88.9 | **9.0** | 28.6 | 90.8 |
| **Twin-SparSight, recall mode** | 3.8M | 310 | 88.3 | 8.8 | **30.8** | **92.8** |

The precision mode needs 41% of the recall mode's compute, with higher pixel precision (89.4 vs. 88.5) but lower
AP<sub>s</sub><sup>3</sup> (28.6 vs. 30.8) and detection rate P<sub>d</sub> (30.4 vs. 34.3); the recall mode
recovers more of the small defects that the global track misses (45.9% vs. 16.7%).

**What the gains come from** (VISION, precision mode, 5-seed cumulative ablation, paired image-bootstrap 95%
intervals for the fixed trained models): native-view training raises AP<sub>s</sub><sup>3</sup> from 5.0 to 18.2
(+13.2 [8.9, 17.5]), gated head fusion adds +4.2 [1.5, 6.5] and Sparse Defect Replay +7.0 [5.1, 9.2]. In three-seed
controls, B0 reaches 5.8 with the same inference, 6.5 when trained for the same number of updates and 4.5 when tiled
at inference, so neither more updates nor inference-time tiling explains the first gain. Stage supervision and size-aware weighting do not consistently improve AP<sub>s</sub><sup>3</sup>,
although the latter improves AUPRO<sub>s</sub> in all five seeds.

**Additional ablation: leave-one-out from the final model** (VISION test, 3 seeds: 42, 1, 2; not in the paper).
Each run removes one component from the full recipe and keeps everything else, including the 20-epoch Sparse Defect
Replay on Core + Mining. Δ is the seed-paired change in AP<sub>s</sub><sup>3</sup> from the final model.

| Removed from the final model | What remains | Precision mode AP<sub>s</sub><sup>3</sup> (seeds 42 / 1 / 2) | Δ (per seed) | Mean Δ | Recall mode mean Δ (per seed) |
|---|---|---|---|---|---|
| none (final model) | everything | 28.6 ± 4.8 (25.4 / 26.3 / 34.0) | – | – | – |
| size-aware supervision (main-head size weighting and the small-only s1, s2 targets) | native views, stage heads on all defects, head fusion, replay | 24.5 ± 2.7 (22.3 / 23.7 / 27.5) | −3.1 / −2.6 / −6.6 | **−4.1** | −4.5 (−5.1 / −3.0 / −5.4) |
| stage supervision (no stage heads, hence also no size-aware targets and no head fusion) | native views, replay | 26.3 ± 2.1 (26.1 / 28.5 / 24.3) | +0.8 / +2.2 / −9.7 | −2.2 | −5.4 (−3.4 / −0.6 / −12.0) |
| native-view training in the first stage (replay still uses native crops) | stage heads, size-aware supervision, head fusion, replay | 24.1 ± 8.6 (26.9 / 14.4 / 31.0) | +1.5 / −11.9 / −3.0 | −4.4 | −7.0 (−3.2 / −15.0 / −2.9) |

Removing size-aware supervision lowers AP<sub>s</sub><sup>3</sup> in every seed and in both modes. Removing stage
supervision or first-stage native-view training lowers the mean, but not in every seed in the precision mode. The
cumulative ablation above attributes +13.2 to native-view training when it is added first; removed from the full
recipe, which still replays native crops, it costs 4.4 on average with a large spread over seeds. Without first-stage
native views, pixel AP also drops (86.9 vs. 88.9 in the precision mode).

**Where to inspect** (VISION, same final model, about 4 native crops per image, AP<sub>s</sub><sup>3</sup>): random
crops 9.9 (no crops: 9.0), most uncertain tiles 24.1, a PPN-style proposal head 17.6, an AutoFocus-style proposal head
27.6, ours 28.6 without a proposal head. Random crops barely help, so the gain comes from where the model looks, not
from the extra crops. With the same merge, our selection is ahead of the AutoFocus-style head on average:

| Selection | Merge | AP<sub>s</sub> | AP<sub>s</sub><sup>3</sup> | P<sub>d</sub> | Precision |
|---|---|---|---|---|---|
| AutoFocus-style head | support-aware (Eq. 4) | 7.8 | 26.0 | 29.7 | 89.5 |
| AutoFocus-style head | max | 8.1 | 27.6 | 32.1 | 89.1 |
| ours (precision mode) | support-aware (Eq. 4) | 9.0 | 28.6 | 30.4 | 89.4 |
| ours | max | 9.1 | 29.3 | 32.0 | 89.0 |

For both selections the support-aware merge raises precision by 0.4 at a cost in AP<sub>s</sub><sup>3</sup> (0.7 and
1.6) and P<sub>d</sub>. With the max merge, the AutoFocus-style head is ahead in one of the three seeds (seed 42:
27.4 vs. 25.8). The PPN- and AutoFocus-style heads are
re-implementations of their selection on our model, not the original systems. With 15-21 crops the AutoFocus-style
head reaches 32.7.

**Latency** (batch 1, from the decoded image to the full-resolution map, 200 test images, FP32):

| Method | A100 | A100 MIG 1g.10gb | Peak memory (MIG) |
|---|---|---|---|
| SegFormer-B0 | 48 ms | 109 ms | 0.75 GB |
| SegFormer-B0, 1536<sup>2</sup> input | 110 ms | 335 ms | 2.71 GB |
| SegFormer-B5 | 95 ms | 443 ms | 2.29 GB |
| Mask2Former (Swin-T) | 99 ms | 372 ms | 1.29 GB |
| **Twin-SparSight, precision mode** | 111 ms | 178 ms | 0.77 GB |
| **Twin-SparSight, recall mode** | 316 ms | 400 ms | 0.76 GB |

On a full A100 the precision mode is no faster than the larger models; its lower compute pays off when the GPU is
limited: on the MIG partition it takes 178 ms: 111 ms for the global pass, 18 ms for candidate selection, 39 ms for
the native crops and 10 ms for host transfer and merging. It is 2.5x faster than SegFormer-B5 and 1.9x faster than B0 at 1536<sup>2</sup>, with
about a third of their peak memory.

**MVTec AD** (Defect Spectrum protocol)

| Method | Params | AP | AP<sub>s</sub> | AP<sub>s</sub><sup>3</sup> | mIoU |
|---|---|---|---|---|---|
| SegFormer-B0 | 3.7M | 90.8 | 10.8 | 22.9 | 87.1 |
| SegFormer-B5 | 84.6M | 92.5 | 12.9 | 25.3 | **88.0** |
| HRNet-W18-small | 3.9M | 90.7 | 18.7 | 33.9 | 86.6 |
| SuperSimpleNet | 33.7M | 88.6 | 12.7 | 24.3 | 83.7 |
| **Twin-SparSight, precision mode** | 3.8M | **93.0** | **22.9** | **46.0** | **88.0** |

GFLOPs count a multiply-add as 2. On VISION, SegFormer-B5 (22x more parameters) remains more accurate overall
(AP, mIoU). **Scope:** the gains are in pixel-level segmentation of small defects. At one false-positive region per
image, SegFormer-B5 detects more small defects (47.4% vs. 32.2%); on the electronics categories of VISION, B0 at
1536<sup>2</sup> is ahead, and on VisA PCB all models stay below 2 AP<sub>s</sub><sup>3</sup>. Like the other supervised
models, Twin-SparSight transfers poorly to held-out categories.

The selection comparison, the 5-seed ablation statistics, the leave-one-out runs and the latency table above (A100 and
MIG) were added for the camera-ready version; their scripts are not yet in this repository.

## Setup

```bash
bash scripts/setup_env.sh          # conda env "sds": Python 3.10, PyTorch 2.3.1 (CUDA 12.1), requirements.txt
bash scripts/download_weights.sh   # ImageNet / ADE20K weights into pretrained/
bash scripts/get_third_party.sh    # competitors' reference code into third_party/ (not needed for ours)
```

**Data** (not redistributed; download from the original sources and accept their licenses):

| Dataset | Put it at | Then run |
|---|---|---|
| [VISION](https://huggingface.co/datasets/VISION-Workshop/VISION-Datasets) (14 categories, COCO polygons) | `data/VISION/<Category>/{train,val}/` | `python tools/prepare_vision.py` (rasterises the masks into `data/VISION_masks/`) |
| [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) | `data/MVTec_AD/<category>/` | nothing |

The splits used in the paper are in `data/splits/` (file names only). VISION: test = the official labelled
`val` split; the official `train` split is divided into Core / Mining / Validation (70/15/15). Two-view training
uses Core, replay uses Core + Mining, and all competitors are trained on Core + Mining. The PCB_2 category
is excluded by a rule fixed before any experiment (`data/splits/vision/sanity_report.json`). MVTec AD follows
the Defect Spectrum protocol: 5 defect images per defect type for training, 20% of the rest for validation.
`python tools/prepare_vision.py` and `python tools/prepare_mvtec_ds.py` regenerate them.

## Twin-SparSight

```bash
# 1) two-view, size-aware training
python tools/train.py --config configs/vision/ours_stage1.yaml
# 2) count the model's native-resolution false positives per image, refine with Sparse Defect Replay
python tools/mine_native_fp.py --exp outputs/vision_ours_stage1 --out data/replay/vision/vision_ours_stage1.json
python tools/train.py --config configs/vision/ours.yaml
# 3) evaluate both operating points (validation selects the threshold; --test adds the test split)
python tools/evaluate_zoom.py --exp outputs/vision_ours --mode precision --test            # strict AP
python tools/evaluate_zoom.py --exp outputs/vision_ours --mode precision --test --tol 3    # 3-px tolerant AP
python tools/evaluate_zoom.py --exp outputs/vision_ours --mode recall --test
```

Other seeds: `--opts seed=1` (outputs go to `<experiment_id>_s1`). For the refinement of another seed, pass its
checkpoint and replay file: `--opts seed=1 refine.init_checkpoint=outputs/vision_ours_stage1_s1/best.pt
refine.replay_file=data/replay/vision/vision_ours_stage1_s1.json`. MVTec AD: replace `vision` by `mvtec_ad`
in the config paths (experiment ids start with `mvtec_`).

## Reproducing the paper

```bash
bash scripts/reproduce.sh vision ours           # and: mvtec_ad ours
bash scripts/reproduce.sh vision baselines      # Table I competitors (MVTec AD: Table II)
bash scripts/reproduce.sh vision ablation       # Table III (the paper uses SEEDS="42 1 2 3 4")
python tools/measure_modes.py                   # end-to-end latency on one GPU (submission-time measurement)
python tools/paper_tables.py --split test       # tables -> outputs/paper/tables/
python tools/analysis/track_disagreement.py --exp outputs/vision_ours --split test   # Fig. 2
python tools/figures/fig3_tradeoff.py --split test                                     # accuracy-compute plot (not in the final paper)
python tools/figures/fig2_qualitative.py --mixed --split test --out outputs/paper/figures   # Fig. 4
for s in train replay pick infer; do python tools/figures/fig1_data.py --step $s; done      # Figs. 1, 3 data
python tools/figures/fig1_model_data.py                                                # Figs. 1, 3 model outputs
python tools/figures/fig_overview.py                                                   # Figs. 1, 3
python tools/analysis/bootstrap_small.py --tol 3   # paired bootstrap of the small-defect AP differences (--tol 0: strict)
```

| Config | Paper |
|---|---|
| `configs/<ds>/ours_stage1.yaml`, `ours.yaml` | ours (with stage-head fusion; before / after Sparse Defect Replay) |
| `configs/<ds>/baselines/*.yaml` | SegFormer-B0/B5, B0 at 1536^2, U-Net, DeepLabV3+, HRNet-W18-small, BiSeNetV2, Mask2Former, DNANet, MSHNet |
| `tools/external/magnet_seg.py`, `supersimplenet_seg.py` | MagNet (VISION), SuperSimpleNet (MVTec AD), with the authors' code (SuperSimpleNet runs in the environment of its repository: PyTorch Lightning, anomalib) |
| `configs/<ds>/ablation/*.yaml` | ablation (two views, stage heads, size-aware supervision, stage-head fusion; refinement controls and replay variants on the unfused model, `refine_unfused.yaml` = Sparse Defect Replay without fusion; update-matched B0) |
| `configs/vision/diagnostics/*.yaml` | small-target models with their authors' recipes and on native crops |
| `tools/external/irstd_sanity.py` | DNANet / MSHNet reproduced on their own benchmarks: DNANet 74.8 mIoU on NUAA-SIRST (published 77.5), MSHNet 67.8 on IRSTD-1k (published 67.2) |

Except for the explicit resolution controls, all competitors use the same splits, base input size, augmentation and
evaluator. Models trained with their own loss
(BiSeNetV2, Mask2Former, DNANet, MSHNet) treat the letterbox padding as background, as in their reference code; the
others ignore it. Training budget: two-view training takes 1.24x the optimizer updates of a whole-image baseline and,
with the 20-epoch refinement, 1.6x in total; `ablation/b0_update_matched.yaml` and the equal-step refinement controls
(`ablation/refine_*.yaml`) separate these extra updates from the method. Changes to the reference
implementations are limited to what the data require and are listed in the paper (SuperSimpleNet samples defect
images only; MagNet uses per-image scales up to the native resolution; Mask2Former is re-headed for two classes;
the small-target models and MagNet are reported with the BCE+Dice recipe because their own objectives did not train
reliably).

## Evaluation protocol (`sds/metrics.py`)

- Pixel AP from score histograms in **logit space** (262,144 bins), equal to the AP on the raw scores up to
  ties; uniform probability bins merge the saturated scores of confident models. Probabilities are kept in
  float64 during evaluation (a float32 sigmoid is exactly 1.0 above logit 16.6); thresholds and AUPRO use an
  8,192-bin logit grid.
- Boundary-tolerant AP: a defect pixel is scored by the maximum prediction within 3 px, and background within
  3 px of a defect is not a negative.
- AUPRO up to FPR 0.3, mIoU (background, defect), pixel precision, and the target-level detection rate P<sub>d</sub>
  at threshold 0.5 (centroid distance < 3 px, as in the infrared small-target literature).
- Thresholds are selected on validation (best pixel F1) and applied unchanged to test, except P<sub>d</sub>; size groups
  use the 33rd/66th percentiles of the training split for every method.

Every run records its config, a run id, split hashes and the git commit; refinement refuses a replay file that
was not mined from its init checkpoint, and an existing output directory is never overwritten.

## Layout

```
sds/            data pipeline, models, losses, metrics
tools/          train / evaluate / two-track inference / mining / efficiency / tables / figures
configs/        one self-contained YAML per experiment (vision/, mvtec_ad/)
data/splits/    split files used in the paper
scripts/        environment, weights, third-party code, full reproduction
tests/          unit tests (python -m pytest tests -q); SDS_E2E=1 runs a synthetic end-to-end check
```

## License

The code in this repository is released under the MIT License. Datasets, pretrained weights and the
third-party code fetched by the scripts keep their own licenses (VISION and MVTec AD: non-commercial research
use; MiT/SegFormer weights: NVIDIA Source Code License, non-commercial; MagNet: AGPL-3.0).

## Citation

```bibtex
@inproceedings{kim2027twinsparsight,
  title     = {{Twin-SparSight}: Balancing Global Context and Native Detail for Lightweight Sparse Defect Inspection},
  author    = {Kim, Junhan and Jeong, Yului and Kim, Kyeonghun and Han, Youngung and Park, Haram and Seo, Yunjin and
               Kim, Youngseo and Yoo, Minjun and Hwang, Giseong and Liao, Ken Ying-Kai and Lee, Hyuk-Jae and Kim, Nam-Joon},
  booktitle = {Proc. IEEE Int. Conf. Consumer Electronics (ICCE)},
  year      = {2027}
}
```

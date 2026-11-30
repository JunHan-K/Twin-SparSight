"""Images shown in Fig. 1 (shared by fig1_data.py, fig1_model_data.py and fig_overview.py; no heavy imports).

(a) TRAIN_ID / TRAIN_COMP: Lens core image and its small defect (8-connected GT component), the same category as the
    inference example of Fig. 3. Picked on 2026-11-30 among Lens core images (>= 3000 px wide) by the local contrast of
    small defects (|mean inside - mean of a 2-6 px ring| / std(ring)), skipping the images of (b).
(b) CONFUSED: Lens images of the replay record (data/replay/vision/vision_ours_stage1.json) with 9 / 13 / 20 native false
    positives, the 20-FP one chosen for spread-out false positives (median nearest-neighbour distance)."""
TRAIN_ID, TRAIN_COMP = "Lens_train_000005", 12
NATIVE_JITTER = (70, -85)  # (dy, dx) px of the native crop centre from the defect, within the +-96 px training jitter
CONFUSED = ["Lens_train_000032", "Lens_train_000043", "Lens_train_000042"]

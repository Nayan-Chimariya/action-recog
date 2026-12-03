"""Inference core shared by the Streamlit app.

Mirrors the preprocessing in action_recognition.ipynb exactly:
  * 16 frames sampled uniformly over the clip
  * center square crop -> resize, BGR -> RGB, uint8 0-255
  * transfer models: EfficientNetV2-B0 (ImageNet) per-frame embeddings -> temporal Transformer head
  * 3D CNN: 16x128x128 frames -> center 112x112 crop -> R(2+1)D network
"""
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf
import keras
from keras import layers

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
DATA_DIR = ROOT / "data"
SEED = 42
N_BENCH = 25


# ---- must match the class registered in the notebook (same package + name) ----
@keras.saving.register_keras_serializable(package="action_recognition")
class PositionalEmbedding(layers.Layer):
    def __init__(self, seq_len, dim, **kwargs):
        super().__init__(**kwargs)
        self.seq_len, self.dim = seq_len, dim

    def build(self, input_shape):
        self.pos = self.add_weight(name="pos", shape=(1, self.seq_len, self.dim),
                                   initializer=keras.initializers.RandomNormal(stddev=0.02))

    def call(self, x):
        return x + self.pos

    def get_config(self):
        return {**super().get_config(), "seq_len": self.seq_len, "dim": self.dim}


# ---------------------------------------------------------------- preprocessing
def preprocess_frame(bgr, size):
    h, w = bgr.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    crop = cv2.resize(bgr[y0:y0 + s, x0:x0 + s], (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def read_frames(path, num_frames):
    """Decode `num_frames` BGR frames sampled uniformly over the whole video."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:  # some containers (webm, some mp4) don't report a count -> read everything
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        if not frames:
            raise IOError(f"could not decode {path}")
        idx = np.linspace(0, len(frames) - 1, num_frames).round().astype(int)
        return [frames[i] for i in idx]
    wanted = np.linspace(0, n - 1, num_frames).round().astype(int)
    frames, i, ok = [], 0, True
    for target in np.unique(wanted):
        while i <= target:
            ok = cap.grab()
            i += 1
            if not ok:
                break
        if not ok:
            break
        ok, f = cap.retrieve()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise IOError(f"could not decode {path}")
    uniq = np.unique(wanted)[: len(frames)]
    pos = np.searchsorted(uniq, wanted).clip(0, len(frames) - 1)
    return [frames[p] for p in pos]


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    info = dict(frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), fps=cap.get(cv2.CAP_PROP_FPS),
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    info["duration"] = info["frames"] / info["fps"] if info["fps"] else float("nan")
    return info


# ---------------------------------------------------------------- models
@dataclass
class ActionModel:
    name: str
    kind: str                     # "transfer" | "cnn3d"
    labels: list
    model: keras.Model
    num_frames: int = 16
    img_size: int = 224           # transfer: backbone input; cnn3d: stored res before crop
    crop: int = 112               # cnn3d only
    _fn: object = field(default=None, repr=False)

    def predict_frames(self, bgr_frames):
        """bgr_frames: list of `num_frames` raw BGR frames -> probability vector."""
        if self.kind == "transfer":
            clip = np.stack([preprocess_frame(f, self.img_size) for f in bgr_frames]).astype(np.float32)
            return self._fn(tf.constant(clip)).numpy()[0]
        clip = np.stack([preprocess_frame(f, self.img_size) for f in bgr_frames])
        m = (self.img_size - self.crop) // 2
        clip = clip[None, :, m:m + self.crop, m:m + self.crop].astype(np.float32)
        return self._fn(tf.constant(clip)).numpy()[0]

    def predict_video(self, path):
        frames = read_frames(path, self.num_frames)
        return self.predict_frames(frames), frames

    def topk(self, probs, k=5):
        idx = np.argsort(probs)[::-1][:k]
        return [(self.labels[i], float(probs[i])) for i in idx]


def load_config():
    p = MODEL_DIR / "config.json"
    return json.load(open(p)) if p.exists() else {}


def labels_101():
    p = MODEL_DIR / "labels.json"
    if p.exists():
        return json.load(open(p))
    import pandas as pd  # fallback: same sorted class list the notebook builds
    return sorted(pd.read_csv(DATA_DIR / "train.csv").label.unique())


def labels_25():
    p = MODEL_DIR / "labels_25.json"
    if p.exists():
        return json.load(open(p))
    # identical to the notebook: sorted(random.Random(SEED).sample(CLASSES, 25))
    return sorted(random.Random(SEED).sample(labels_101(), N_BENCH))


# UCF101 actions that can realistically be performed in front of a laptop webcam indoors.
# Restricting to these removes impossible answers (Surfing, Skiing, ...) and renormalises
# probability mass over plausible ones. Best on test set (F1 >= 0.9): PlayingGuitar, Typing,
# Knitting, CuttingInKitchen, WritingOnBoard, Drumming, PlayingFlute/Violin/Piano, Mixing.
WEBCAM_CLASSES = [
    "ApplyEyeMakeup", "ApplyLipstick", "BlowDryHair", "BlowingCandles", "BodyWeightSquats",
    "BoxingPunchingBag", "BrushingTeeth", "CuttingInKitchen", "Drumming", "Hammering",
    "HandstandPushups", "Haircut", "HeadMassage", "HulaHoop", "JugglingBalls", "JumpRope",
    "JumpingJack", "Knitting", "Lunges", "Mixing", "MoppingFloor", "Nunchucks", "PlayingCello",
    "PlayingDaf", "PlayingFlute", "PlayingGuitar", "PlayingPiano", "PlayingSitar", "PlayingTabla",
    "PlayingViolin", "PullUps", "PushUps", "ShavingBeard", "TaiChi", "Typing", "WallPushups",
    "WritingOnBoard", "YoYo",
]


def class_mask(labels, allowed):
    """Boolean mask over `labels`; all-True if no label is allowed (e.g. a 25-class model)."""
    m = np.array([l in allowed for l in labels])
    return m if m.any() else np.ones(len(labels), bool)


def restrict(probs, mask):
    p = np.where(mask, probs, 0.0)
    s = p.sum()
    return p / s if s > 0 else probs


_BACKBONE = None


def get_backbone(img_size=224):
    global _BACKBONE
    if _BACKBONE is None:
        bb = keras.applications.EfficientNetV2B0(include_top=False, weights="imagenet",
                                                 pooling="avg", input_shape=(img_size, img_size, 3))
        bb.trainable = False
        _BACKBONE = bb
    return _BACKBONE


MODEL_SPECS = {
    "Transfer Transformer · 101 classes": ("action_transformer.keras", "transfer", labels_101),
    "Transfer Transformer · 25 classes": ("transfer_transformer_25.keras", "transfer", labels_25),
    "3D CNN v2 (regularised) · 25 classes": ("r2plus1d_scratch_25_v2.keras", "cnn3d", labels_25),
    "3D CNN v1 from scratch · 25 classes": ("r2plus1d_scratch_25.keras", "cnn3d", labels_25),
}


def available_models():
    return [n for n, (f, _, _) in MODEL_SPECS.items() if (MODEL_DIR / f).exists()]


def load_action_model(name):
    fname, kind, labels_fn = MODEL_SPECS[name]
    cfg = load_config()
    model = keras.models.load_model(MODEL_DIR / fname, compile=False)
    nf = model.input_shape[1]
    if kind == "transfer":
        bb = get_backbone(cfg.get("img_size", 224))
        img = bb.input_shape[1]

        @tf.function(input_signature=[tf.TensorSpec([nf, img, img, 3], tf.float32)])
        def fn(clip):
            return model(bb(clip, training=False)[None], training=False)

        am = ActionModel(name, kind, labels_fn(), model, nf, img)
    else:
        crop = model.input_shape[2]
        store = crop + 16  # notebook caches 128px frames and center-crops 112

        @tf.function(input_signature=[tf.TensorSpec([1, nf, crop, crop, 3], tf.float32)])
        def fn(clip):
            return model(clip, training=False)

        am = ActionModel(name, kind, labels_fn(), model, nf, store, crop)
    am._fn = fn
    am.predict_frames([np.zeros((240, 320, 3), np.uint8)] * nf)  # warm-up / trace
    return am


def test_split_df():
    """Group-wise test set used in the notebook (UCF101 groups 1-7)."""
    import pandas as pd
    df = pd.concat([pd.read_csv(DATA_DIR / f"{s}.csv") for s in ["train", "val", "test"]], ignore_index=True)
    df["group"] = df.clip_name.str.extract(r"_g(\d+)_c\d+$")[0].astype(int)
    df["path"] = df.clip_path.str.lstrip("/").map(lambda p: str(DATA_DIR / p))
    return df[df.group <= 7].reset_index(drop=True)

"""Streamlit app — live human action recognition (UCF101).

Run:  source .venv/bin/activate && streamlit run app.py
"""
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import altair as alt
import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

import webrtc_patch  # noqa: F401  fixes DTLS handshake hang with OpenSSL >= 3.5 (see module docstring)
import ar_core as core

st.set_page_config(page_title="Action Recognition", page_icon="🎬", layout="wide")


# ---------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading model (first time downloads ImageNet backbone)…")
def get_model(name):
    return core.load_action_model(name)


@st.cache_data
def get_test_df():
    return core.test_split_df()


def top_chart(top, height=210):
    d = pd.DataFrame(top, columns=["action", "probability"])
    return (alt.Chart(d).mark_bar(cornerRadiusEnd=3)
            .encode(x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                    y=alt.Y("action:N", sort="-x", title=None),
                    color=alt.condition(alt.datum.probability == d.probability.max(),
                                        alt.value("#2f7ed8"), alt.value("#9db9d8")),
                    tooltip=["action", alt.Tooltip("probability:Q", format=".1%")])
            .properties(height=height))


def frame_strip(frames, n=8):
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    st.image([core.preprocess_frame(frames[i], 160) for i in idx], width=110)  # already RGB


# ---------------------------------------------------------------- sidebar
cfg = core.load_config()
models = core.available_models()
if not models:
    st.error("No trained models in `models/`. Run `action_recognition.ipynb` first.")
    st.stop()

with st.sidebar:
    st.title("🎬 Action Recognition")
    model_name = st.selectbox("Model", models, index=0)
    am = get_model(model_name)
    st.caption(f"{len(am.labels)} classes · {am.num_frames} frames/clip · "
               f"{'EfficientNetV2-B0 + Transformer' if am.kind == 'transfer' else 'R(2+1)D from scratch'}")
    if cfg and "101" in model_name:
        c1, c2 = st.columns(2)
        c1.metric("Test top-1", f"{cfg['test_top1']:.1%}")
        c2.metric("Test top-5", f"{cfg['test_top5']:.1%}")
    bench_csv = core.REPORT_DIR / "benchmark_25_classes.csv"
    if bench_csv.exists() and "25" in model_name:
        b = pd.read_csv(bench_csv, index_col=0)
        if am.kind == "transfer":
            key = "Transfer"
        else:
            key = "v2" if "v2" in model_name else ("v1" if b.index.str.contains("v1").any() else "3D CNN")
        rows = b[b.index.str.contains(key, regex=False)]
        if len(rows):
            row = rows.iloc[0]
            c1, c2 = st.columns(2)
            c1.metric("Test top-1", f"{row.top1:.1%}")
            c2.metric("Test top-5", f"{row.top5:.1%}")
    webcam_mode = st.toggle("Webcam mode: indoor actions only", value=True,
                            help="Restricts answers to UCF101 actions you can do in front of a webcam "
                                 "(no Surfing, Skiing…) and renormalises the probabilities. "
                                 "Applies to the live and upload tabs.")
    MASK = core.class_mask(am.labels, core.WEBCAM_CLASSES) if webcam_mode else np.ones(len(am.labels), bool)
    if webcam_mode:
        st.caption(f"{int(MASK.sum())} of {len(am.labels)} actions allowed")
    with st.expander(f"Recognised actions ({len(am.labels)})"):
        st.write(", ".join(am.labels))
    st.caption("Evaluated on a group-wise split: test actors/scenes never seen in training.")

tab_live, tab_upload, tab_samples, tab_report = st.tabs(
    ["📹 Live webcam", "📁 Upload video", "🎞️ Test-set samples", "📊 Model report"])


# ---------------------------------------------------------------- live webcam
class LiveProcessor(VideoProcessorBase):
    """Keeps a rolling buffer of `num_frames` frames spread over `window_s` seconds.
    A background thread classifies the buffer every `every_s` seconds so video never stalls."""

    def __init__(self, model, window_s, every_s, smooth, mask):
        self.am, self.window_s, self.every_s, self.smooth, self.mask = model, window_s, every_s, smooth, mask
        self.buf = deque(maxlen=model.num_frames)
        self.last_sample = 0.0
        self.lock = threading.Lock()
        self.probs, self.latency_ms = None, None
        self._stop = threading.Event()
        threading.Thread(target=self._worker, daemon=True).start()

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        now = time.time()
        if now - self.last_sample >= self.window_s / self.am.num_frames:
            self.last_sample = now
            h, w = img.shape[:2]
            self.buf.append(cv2.resize(img, (320, int(320 * h / w))))
        out = img.copy()
        with self.lock:
            probs = self.probs
        fill = len(self.buf) / self.am.num_frames
        cv2.rectangle(out, (0, 0), (out.shape[1], 46), (0, 0, 0), -1)
        if probs is not None and fill >= 1:
            i = int(np.argmax(probs))
            cv2.putText(out, f"{self.am.labels[i]}  {probs[i]:.0%}", (12, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 255, 80), 2, cv2.LINE_AA)
        else:
            cv2.putText(out, f"buffering... {fill:.0%}", (12, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)
        cv2.rectangle(out, (0, 44), (int(out.shape[1] * fill), 46), (47, 126, 216), -1)
        return av.VideoFrame.from_ndarray(out, format="bgr24")

    def _worker(self):
        while not self._stop.is_set():
            time.sleep(self.every_s)
            if len(self.buf) < self.am.num_frames:
                continue
            frames = list(self.buf)
            t0 = time.time()
            p = core.restrict(self.am.predict_frames(frames), self.mask)
            with self.lock:
                self.latency_ms = (time.time() - t0) * 1000
                # exponential smoothing reduces flicker between consecutive windows
                self.probs = p if self.probs is None or len(self.probs) != len(p) else \
                    self.smooth * self.probs + (1 - self.smooth) * p

    def on_ended(self):
        self._stop.set()


with tab_live:
    left, right = st.columns([3, 2])
    with right:
        st.subheader("Settings")
        window_s = st.slider("Temporal window (s)", 2.0, 10.0, 5.0, 0.5,
                             help=f"{am.num_frames} frames are spread over this window. Training clips "
                                  "averaged ~7 s, so 4–7 s matches what the model saw.")
        every_s = st.slider("Predict every (s)", 0.25, 2.0, 0.5, 0.25)
        smooth = st.slider("Smoothing", 0.0, 0.9, 0.5, 0.1, help="0 = raw predictions, higher = steadier")
        res = st.selectbox("Camera resolution", ["1280×720", "960×540", "640×480"], index=0,
                           help="Display quality only; the model always sees 224×224. Lower it if the "
                                "video stutters. Takes effect after STOP → START.")
        cam_w, cam_h = map(int, res.split("×"))
        st.info("**What works:** the model mostly recognises the *object* in the scene, as UCF101 is "
                "scene-biased. Most reliable on the test set (F1 ≥ 0.9): **PlayingGuitar**, **Typing**, "
                "**Knitting**, **CuttingInKitchen**, **WritingOnBoard**, **Drumming**, **PlayingFlute / "
                "Violin / Piano**, **Mixing** (stirring a bowl), **BlowDryHair**, **ApplyLipstick**.\n\n"
                "**Hard:** body-only exercises (JumpingJack, Squats, Lunges: F1 ≈ 0.45 even on test "
                "videos). Show your whole body, fill the frame, keep the action going for the full window, "
                "and use good lighting.")
    with left:
        ctx = webrtc_streamer(
            key=f"live-{model_name}-{res}",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: LiveProcessor(am, window_s, every_s, smooth, MASK),
            media_stream_constraints={"video": {"width": {"ideal": cam_w}, "height": {"ideal": cam_h},
                                                "frameRate": {"ideal": 30}}, "audio": False},
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            async_processing=True,
        )
    if ctx.video_processor:  # push slider changes into the running processor
        ctx.video_processor.window_s, ctx.video_processor.every_s = window_s, every_s
        ctx.video_processor.smooth, ctx.video_processor.mask = smooth, MASK
    with right:
        st.subheader("Live top-5")
        chart_slot, stat_slot = st.empty(), st.empty()
    while ctx.state.playing and ctx.video_processor:
        vp = ctx.video_processor
        with vp.lock:
            probs, lat = vp.probs, vp.latency_ms
        if probs is not None:
            chart_slot.altair_chart(top_chart(am.topk(probs)), width="stretch")
            stat_slot.caption(f"inference {lat:.0f} ms / window · buffer {len(vp.buf)}/{am.num_frames}")
        time.sleep(0.4)


# ---------------------------------------------------------------- upload
with tab_upload:
    up = st.file_uploader("Upload a short video of one action", type=["mp4", "avi", "mov", "mkv", "webm", "m4v"])
    compare = st.checkbox("Compare all available models", value=False)
    if up is not None:
        with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as f:
            f.write(up.getbuffer())
            path = f.name
        info = core.video_info(path)
        c1, c2 = st.columns([3, 2])
        with c1:
            if Path(up.name).suffix.lower() in {".mp4", ".webm", ".mov", ".m4v"}:
                st.video(up)
            st.caption(f"{info['width']}×{info['height']} · {info['fps']:.0f} fps · {info['duration']:.1f} s")
        with c2:
            with st.spinner("Classifying…"):
                t0 = time.time()
                probs, frames = am.predict_video(path)
                probs = core.restrict(probs, MASK)
                dt = time.time() - t0
            top = am.topk(probs)
            st.metric("Prediction", top[0][0], f"{top[0][1]:.1%} confidence", delta_color="off")
            st.altair_chart(top_chart(top), width="stretch")
            st.caption(f"{dt * 1000:.0f} ms incl. decoding")
        st.markdown("**Frames the model saw** (8 of 16, uniformly sampled)")
        frame_strip(frames)
        if compare:
            rows = []
            for n in models:
                m = get_model(n)
                p, _ = m.predict_video(path)
                t = m.topk(p, 3)
                rows.append({"model": n, "top-1": t[0][0], "conf": f"{t[0][1]:.1%}",
                             "2nd": f"{t[1][0]} ({t[1][1]:.0%})", "3rd": f"{t[2][0]} ({t[2][1]:.0%})"})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            if any("25" in n for n in models):
                st.caption("25-class models can only answer with one of their 25 actions.")


# ---------------------------------------------------------------- test-set samples
with tab_samples:
    tdf = get_test_df()
    tdf = tdf[tdf.label.isin(am.labels)]
    c1, c2 = st.columns([1, 3])
    with c1:
        cls = st.selectbox("Class", ["(random)"] + am.labels)
        go = st.button("🎲 Classify a test clip", type="primary")
    if go:
        pool = tdf if cls == "(random)" else tdf[tdf.label == cls]
        row = pool.sample(1).iloc[0]
        probs, frames = am.predict_video(row.path)
        top = am.topk(probs)
        ok = top[0][0] == row.label
        with c2:
            st.markdown(f"**{row.clip_name}** — true: `{row.label}` → predicted: `{top[0][0]}` "
                        f"{'✅' if ok else '❌'}")
            frame_strip(frames)
            st.altair_chart(top_chart(top), width="stretch")


# ---------------------------------------------------------------- report
with tab_report:
    if cfg:
        c = st.columns(4)
        c[0].metric("Test top-1 (101)", f"{cfg['test_top1']:.1%}")
        c[1].metric("Test top-5 (101)", f"{cfg['test_top5']:.1%}")
        c[2].metric("Macro-F1 (101)", f"{cfg['test_macro_f1']:.3f}")
        c[3].metric("Mean-pool baseline top-1", f"{cfg['baseline_test_top1']:.1%}")
    if bench_csv.exists():
        st.subheader("Benchmark — 3D CNN from scratch vs transfer learning (25 classes)")
        st.dataframe(pd.read_csv(bench_csv, index_col=0).round(3), width="stretch")
    for title, fn in [("Benchmark", "benchmark_25_classes.png"),
                      ("Training curves — Transformer (101)", "curves_transformer.png"),
                      ("Training curves — 3D CNN (25)", "curves_r2plus1d_25.png"),
                      ("Per-class F1 (101)", "per_class_f1.png"),
                      ("Confusion matrix (101)", "confusion_matrix.png")]:
        p = core.REPORT_DIR / fn
        if p.exists():
            with st.expander(title, expanded=title == "Benchmark"):
                st.image(str(p))

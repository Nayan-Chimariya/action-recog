# Code Explanation

This document walks through the code **top to bottom**:

1. `action_recognition.ipynb`, the full pipeline, cell by cell (§1–§10).
2. `ar_core.py` and `app.py`, the Streamlit application (§11–§12).

For *why* the design choices were made and *what the results mean*, see `PROJECT_REPORT.md`.

> **Two notebooks.**
> - `action_recognition_v1.ipynb` is the frozen first run. It contains every training log of Part A and of 3D CNN v1, and its benchmark compares two models.
> - `action_recognition.ipynb` is the final version. It adds §6.3 (v1 error analysis), §6.4 (3D CNN v2) and a three-way comparison in §6.5.
>
> All other cells are identical. When the final notebook is re-run, models that already finished training are **reloaded** from disk instead of retrained, and their saved training log is printed instead.

---

## 0. Big picture

```
CSV + .avi files
   │  §1 EDA, leakage check, group-wise re-split
   ▼
df (one row per clip: path, label, group, split, video metadata)
   │  §2 load_clip(): 16 uniform frames → center crop → resize → RGB
   ├──────────────► EfficientNetV2-B0 (frozen) → features/*.npy  (N, views, 16, 1280) float16
   │                    │  §3 mean-pool baseline + Temporal Transformer (101 classes)
   │                    │  §4 curves  §5 test evaluation
   │                    ▼
   │                models/action_transformer.keras ──► §7 prediction, §8 export ──► app.py
   │
   └──────────────► 128×128 pixel clips → features/clips25_*.npy (memmap uint8)
                        │  §6 R(2+1)D 3D CNN from scratch (v1, v2) vs transfer (25 classes)
                        ▼
                    models/r2plus1d_scratch_25*.keras, reports/benchmark_25_classes.*
```

Folders created by the notebook: `features/` (caches, regenerable), `models/` (trained models and metadata) and `reports/` (figures, CSV histories, the classification report).

---

## 1. Setup

### Cell: imports
- Standard libraries: `os, json, re, time, random, pathlib, ThreadPoolExecutor, deque`.
- Data and plotting: `cv2` (video decoding), `numpy`, `pandas`, `matplotlib`, `seaborn`, `tqdm`.
- `os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"` silences TensorFlow's C++ info logs. It must be set **before** `import tensorflow`.
- `keras.utils.set_random_seed(42)` seeds Python, NumPy and TensorFlow together, for reproducibility.
- `cv2.setNumThreads(1)`: OpenCV would otherwise start its own thread pool inside each of our decoding threads, which oversubscribes the CPU. We parallelise across videos instead.
- The cell prints the TF/Keras versions and the visible GPUs, as proof that the Metal GPU is in use.

### Cell: configuration
All the knobs live in one place.

| Name | Value | Meaning |
|---|---|---|
| `DATA_DIR, FEAT_DIR, MODEL_DIR, REPORT_DIR` | `data/`, `features/`, `models/`, `reports/` | Input data, caches, trained models and figures |
| `NUM_FRAMES` | 16 | Frames sampled per clip |
| `IMG_SIZE` | 224 | Backbone input resolution |
| `FEAT_BATCH` | 8 | Videos per backbone forward pass (8 × 16 = 128 frames) |
| `N_WORKERS` | 6 | Video-decoding threads |
| `CLASS_SUBSET`, `MAX_VIDEOS_PER_CLASS` | `None` | Optional data stripping, for weaker machines |
| `BATCH_SIZE, EPOCHS, LR, WEIGHT_DECAY, LABEL_SMOOTHING` | 64, 80, 1e-3, 1e-4, 0.1 | Training defaults for the transformer heads |
| `RETRAIN` | `False` | If `False`, finished runs (checkpoint + history + metadata on disk) are reloaded instead of retrained |

---

## 2. §1 Dataset analysis (EDA)

### Cell: read the CSVs
This reads `train.csv / val.csv / test.csv` (columns `clip_name, clip_path, label`) and prints the size and class count of each provided split.

### Cell: build the master table `df`
- Concatenates the three CSVs and remembers where each row came from (`orig_split`).
- `path`: the absolute location of each `.avi`.
- `group` is parsed with the regex `_g(\d+)_c\d+$` from `v_<Action>_g<group>_c<clip>`. In UCF101, a group is one long source video: the same actor, scene and camera.
- `group_id = label + "_g" + group` uniquely identifies a source video.
- The cell prints the number of missing files (0) and the number of groups per class (25 for every class).

### Cell: class distribution
A horizontal bar plot of clips per class, saved as `reports/class_distribution.png`. It prints the imbalance ratio, max/min = 2.65, which is mild, so no resampling is done.

### Cell: leakage check
For each pair of provided splits, it counts the `group_id`s that appear in both. The result is 1,269 shared between train and val, and 1,274 between train and test. Near-identical clips of the same scene appear on both sides, so the provided split would inflate test accuracy.

### Cell: group-wise re-split
- `np.select([group <= 7, group <= 10], ["test", "val"], default="train")` implements the official UCF101 protocol (test = groups 1–7), plus groups 8–10 for validation.
- It then applies the optional `CLASS_SUBSET` / `MAX_VIDEOS_PER_CLASS`. The per-class cap uses shuffle + `groupby().cumcount()`, because `groupby().apply` drops the group columns in pandas 3.
- `CLASSES` is the sorted list of labels, `label2idx` maps each label to an integer, and `df["y"]` holds the integer labels.
- **`assert`** checks that no `group_id` is shared between any two splits. The notebook stops if leakage is ever reintroduced.

### Cell: video metadata
`video_meta(path)` opens each video with OpenCV and reads the frame count, fps, width and height from the container header, without decoding any frames. It runs over all 13,451 videos with a thread pool. `duration = frames / fps`. The output is a `describe()` table.

### Cell: metadata plots
Histograms of duration and of frames per clip, plus a resolution bar chart (`reports/video_properties.png`). The cell prints the shortest and longest classes and checks that every clip has at least 16 frames.

---

## 3. §2 Preprocessing

### Cell: `load_clip`, `bounded_map`, `preprocess_frame` + visual check

**`load_clip(path, num_frames=16, size=224)`** returns `(num_frames, size, size, 3)` as `uint8` RGB.
1. `n = CAP_PROP_FRAME_COUNT`, then `wanted = linspace(0, n-1, num_frames).round()` picks evenly spaced frame indices.
2. It walks through the file **sequentially**: `cap.grab()` advances one frame without decoding the image, and `cap.retrieve()` decodes only the wanted frames. That is much faster than seeking, and seeking in `.avi` is unreliable.
3. If a file is shorter or truncated, `searchsorted` maps every wanted index to the nearest decoded frame. Duplicates are fine.
4. Each frame goes through `preprocess_frame`.

**`preprocess_frame(bgr, size)`**: center square crop (`min(h, w)`) → `cv2.resize(INTER_AREA)` → BGR→RGB.

**`bounded_map(fn, items, workers, ahead)`**: a thread-pool map that keeps results **in order** and has **at most `ahead` tasks in flight**. Each time a result is consumed, the next item is submitted. This keeps RAM flat (a few tens of MB) instead of buffering thousands of decoded clips.

**Visual check:** 5 random classes × 8 of the 16 sampled frames (`reports/sample_frames.png`). It confirms that the crop, the colors and the temporal coverage are right.

### Cell: feature extraction
- `backbone = EfficientNetV2B0(include_top=False, weights="imagenet", pooling="avg")`, frozen (`trainable = False`). Its output is 1280-dimensional, and the model includes its own input rescaling, so it takes pixel values from 0 to 255.
- `embed` is a `tf.function` with a fixed `input_signature` of `[None, 224, 224, 3]`. Variable batch sizes then never trigger a re-trace.
- **`extract_split(split, with_flip)`**:
  - Returns the cached `features/{split}_16f.npy` if it exists with the right number of rows.
  - Otherwise it allocates `(N, views, 16, 1280)` as float16, streams clips through `bounded_map(load_clip)`, stacks 8 clips into 128 frames, embeds them and reshapes back to `(8, 16, 1280)`.
  - With `with_flip=True` (training set only), it also embeds `x[:, :, ::-1]`, the horizontally flipped frames, as a second view.
  - It saves the array and records the extraction time in `{split}_16f_time.json`, which the benchmark uses later.
- The result is `X[split]` (features) and `Y[split]` (integer labels). Their row order equals `df[df.split == split]`.

---

## 4. §3 Models

### Cell: layers and model builders
- **`PositionalEmbedding`** is a custom Keras layer holding a trainable `(1, 16, dim)` tensor that is added to the input. It is decorated with `@register_keras_serializable(package="action_recognition")` and implements `get_config()`, so `.keras` files can be saved and **reloaded**. `ar_core.py` registers the identical class for the app.
- **`transformer_block(x, dim, heads, ff_dim, drop)`** is a pre-norm transformer encoder block:
  - `LN → MultiHeadAttention(heads, key_dim = dim / heads, dropout) → Dropout → + residual`
  - `LN → Dense(ff_dim, gelu) → Dropout → Dense(dim) → Dropout → + residual`
- **`build_temporal_transformer(...)`**: `Input(16, 1280) → GaussianNoise(0.1) → Dropout(0.2) → LN → Dense(256) → PositionalEmbedding → 2 × transformer_block → LN → GlobalAveragePooling1D → Dropout(0.4) → Dense(num_classes, softmax)`. The noise and dropout layers are active only during training.
- **`build_meanpool_baseline(...)`**: `Input → GlobalAveragePooling1D` (mean over time, so frame order is ignored) `→ LN → Dropout(0.3) → Dense(softmax)`.
- `model = build_temporal_transformer(); model.summary()` prints the architecture table (1.42M parameters).

### Cell: data pipeline and training utilities
- **`TrainFeatures(PyDataset)`** is a Keras-native batch generator:
  - `__getitem__` takes a shuffled slice of indices, sorts it (faster memory access), picks a **random view** (original or flipped) for each sample, casts to float32 and one-hot encodes the labels. One-hot labels are required for label smoothing.
  - `on_epoch_end` reshuffles.
- `X_val`, `X_test`: view 0 only (no augmentation at evaluation).
- **`compile_model(m, steps_per_epoch, epochs, lr, wd, warmup_epochs=3)`**:
  - `CosineDecay(initial=0, decay_steps=total-warm, warmup_target=lr, warmup_steps=warm)` gives a linear warm-up from 0 to `lr`, then a cosine decay to 0. Warm-up is capped at `epochs - 1` so that very short runs remain valid.
  - The optimizer is `AdamW(weight_decay=wd)`, the loss is `CategoricalCrossentropy(label_smoothing=0.1)`, and the metrics are `accuracy` and `top5`.
- **`fit(m, name, train, val, epochs, patience, lr, wd)`**:
  - **Reuse path:** if `models/{name}.keras`, `reports/{name}_history.csv` and `reports/{name}_meta.json` all exist and `RETRAIN` is False, it loads the best weights into `m`, rebuilds a `History` object from the CSV, **prints the saved epoch-by-epoch log**, and returns it.
  - **Training path:**
    - `EarlyStopping(val_accuracy, patience, restore_best_weights=True)`.
    - `ModelCheckpoint(save_best_only)`, which saves the best-validation model.
    - `CSVLogger`, which writes the history.
    - After training, it writes the meta JSON (seconds, epochs, lr, wd).
  - It returns `(history, seconds)`.

### Cell: train the baseline
`baseline.summary()`, then `fit(..., epochs=40, patience=8)`.

### Cell: train the Temporal Transformer
`fit(model, "action_transformer", train_ds, (X_val, y_val))` with the defaults: 80 epochs max, patience 12. `verbose=2` prints one line per epoch: loss, accuracy, top-5, and the same for validation.

---

## 5. §4 Training curves

**`plot_history(h, title, fname)`** draws three panels (loss, top-1, top-5), each with train and validation curves. It marks the best validation epoch and saves the figure to `reports/`. It is called for the baseline and the Transformer.

The markdown note explains why train accuracy can sit *below* val accuracy early on: dropout and noise are active only during training, and label smoothing caps the training confidence.

---

## 6. §5 Test-set evaluation (101 classes)

### Cell: headline metrics
For both models, it predicts on `X_test` and prints **top-1, top-5** (`top_k_accuracy_score`) and **macro-F1** (each class weighted equally). The Transformer's probabilities are kept as `probs` and `y_pred`.

### Cell: per-class report
`classification_report(output_dict=True)` gives precision, recall, F1 and support per class. It is saved to `reports/classification_report.csv`. The cell plots the 15 hardest and the 15 easiest classes by F1 (`per_class_f1.png`).

### Cell: confusion matrix
A 101×101 matrix **normalised by the true class**, so each row shows recall and how the misses spread across other classes. It is drawn as a heatmap (`confusion_matrix.png`).

### Cell: most confused pairs
Using the raw-count confusion matrix with the diagonal zeroed, it lists the 15 largest off-diagonal entries as (true, predicted as, number of clips, % of the true class).

---

## 7. §6 Benchmark: 3D CNN from scratch vs transfer (25 classes)

### Cell: choose the 25 classes
`BENCH_CLASSES = sorted(random.Random(42).sample(CLASSES, 25))` is a seeded, reproducible and unbiased draw. `bdf` is the subset of `df`, and `yb` holds labels 0–24.

### Cell: pixel-clip cache
**`cache_clips(split, n_frames=16)`**:
- Decodes each clip with `load_clip(path, n_frames, 128)` straight into a **disk-backed `np.lib.format.open_memmap`** file (`features/clips25_{split}_{n}x128.npy`, uint8). RAM stays flat regardless of the dataset size.
- If the cache already exists with the correct shape, it is reopened read-only (`mmap_mode="r"`).
- `CLIPS[split]` holds the arrays and `YB[split]` the labels.

### Cell: clip loader and 3D CNN architecture
- **`ClipDataset(PyDataset)`** (v1 pipeline):
  - For training, each clip gets its own **random 112×112 crop** of the 128×128 frames and a 50% **horizontal flip**.
  - For val/test, it takes the **center** 112 crop.
  - It returns float32 clips `(B, 16, 112, 112, 3)` and one-hot labels.
  - `workers=4` prefetches batches in threads.
- **`conv_bn(x, f, k, s, relu)`**: `Conv3D(no bias) → BatchNorm → ReLU (optional)`. The bias is dropped because BatchNorm already has a shift.
- **`r2plus1d_block(x, f, (st, ss))`**:
  - Spatial conv `1×3×3`, stride `(1, ss, ss)`, then temporal conv `3×1×1`, stride `(st, 1, 1)`. This is the **(2+1)D factorisation**.
  - A 1×1×1 projection shortcut is used when the shape changes.
  - It ends with `Add → ReLU`, which makes it a residual block.
- **`build_r2plus1d(num_classes, width=32, dropout=0.5)`**:
  - `Rescaling(1/127.5, offset=-1)` maps pixels to [-1, 1].
  - Stem: `Conv3D 3×7×7`, stride (1,2,2) → `MaxPool3D (1,2,2)`.
  - 4 residual stages with widths 32/64/128/256 and strides (1,1)/(2,2)/(2,2)/(2,2), giving a feature map of 2×4×4×256.
  - `GlobalAveragePooling3D → Dropout → Dense(softmax)`.
  - `cnn3d.summary()` prints the layer table (727k parameters).

### Cell: §6.1 train v1
- Datasets use batch size 16.
- `fit(cnn3d, "r2plus1d_scratch_25", ..., epochs=40, patience=10, lr=1e-3)`, with the default weight decay of 1e-4.
- This is the long cell: about 3.3 min per epoch, about 2.2 h for v1.

### Cell: §6.2 transfer model on the same 25 classes
- `bench_subset(split)` selects the 25-class rows from the cached 101-class features `X`, so no re-extraction is needed, and remaps the labels to 0–24.
- An **`assert`** checks that the test labels and their order are identical to the 3D CNN test set, which proves both models are evaluated on exactly the same clips.
- It trains `build_temporal_transformer(num_classes=25)` with the same `fit`.

### Cell: §6.3 v1 error analysis *(final notebook only)*
- Per-class F1 of v1 vs the transfer model, sorted by the difference.
- Agreement counts: both correct, only the 3D CNN correct, only transfer correct, both wrong.
- **"Sink" classes**: how many times each class is predicted, divided by how many times it truly occurs. A value above 1 means the model over-predicts that class.
- Training dynamics: the best epoch, val vs test accuracy, and the epoch-to-epoch spread of val accuracy.
- The markdown cell below it states the findings and how they shaped v2.

### Cells: §6.4 v2 *(final notebook only)*
- **Cache 48 frames** per clip for train and test (`cache_clips(s, 48)`).
- **`multiscale_corner_crop(clip)`**:
  - Picks a crop side `c = 128 × scale`, with scale from {1, 0.875, 0.75, 0.66} (TSN scale set).
  - Picks a position from the 4 corners or the center.
  - Applies the **same crop to every frame**, so motion stays consistent, then resizes to 112.
- **`ClipDatasetV2`**:
  - For each sample, **TSN segment sampling**: `t = arange(16) × 3 + randint(0, 3, 16)`, meaning one random frame from each of 16 segments of 3 cached frames.
  - Then the multi-scale corner crop and a 50% flip.
  - A new set of frames is drawn every time the sample is loaded.
- A visual check draws 4 random augmentations of the same clip.
- **Training:** `build_r2plus1d(25, dropout=0.8)` and `fit(..., epochs=60, patience=60, lr=1e-3, wd=0.05)`. Patience equal to the number of epochs means no early stopping: the cosine schedule runs to 0 and the best-val checkpoint is kept.

### Cells: §6.5 comparison
- Training curves for each model, plus an **overfitting figure** with v1 and v2 train/val accuracy on shared axes and the train−val gap per epoch (`overfitting_v1_vs_v2.png`).
- **`multiview_predict(model, clips48)`**:
  - For each of the 3 temporal phases (frames `phase::3`) × {original, flipped}, it runs the model on the center crop.
  - It averages the 6 softmax outputs.
  - It calls the model directly instead of `model.predict`, which avoids re-tracing in the loop.
- **Latency**:
  - `f3d` runs the 3D CNN on one clip.
  - `ftl` runs backbone embed + head on one clip.
  - Each is warmed up once, then timed over 20 runs.
  - Video decoding is excluded, since it is identical for every model.
- **The benchmark table** (`reports/benchmark_25_classes.csv`):
  - Accuracy metrics: top-1, top-5, macro-F1, 6-view top-1.
  - Train−val gap at the best epoch.
  - Model size: trainable and total parameters (the transfer total includes the frozen backbone).
  - Cost: epochs, training minutes and latency. The transfer training time includes its pro-rated share of feature extraction.
- **The benchmark figure**: a metric bar chart plus three 25×25 confusion matrices (`benchmark_25_classes.png`).

---

## 8. §7 Prediction on raw videos

- **`predict_video(path, model, top_k=5)`** runs the whole inference pipeline on any video file: `load_clip` → `embed` → `model.predict` → the top-k labels with probabilities.
- **Grid demo:** 8 random test clips. Each shows its middle frame, the true label, the top 3 predictions and the inference time. The title is green if correct and red if wrong (`sample_predictions.png`).
- **Deep dive:** one clip with its first, middle and last frames next to a top-5 probability bar chart.

## 9. §8 Export

- `model.save("models/action_transformer.keras")` saves the app model.
- `labels.json` (101 labels in index order), `labels_25.json` (the benchmark classes) and `config.json` (preprocessing settings + test metrics) are written alongside.
- **Sanity check:** the saved model is reloaded and its predictions are asserted to match the in-memory model to within 1e-4. That proves the custom layer serialises correctly.

## 10. Summary cell
A markdown recap of the conclusions.

---

## 11. `ar_core.py`: inference core for the app

| Part | What it does |
|---|---|
| `PositionalEmbedding` | Identical to the notebook class (same registered package and name), so that `.keras` files load |
| `preprocess_frame` | Identical to the notebook: center square crop → resize (`INTER_AREA`) → RGB |
| `read_frames(path, n)` | Same sequential grab/retrieve uniform sampling as `load_clip`, returning raw BGR frames. If a container does not report a frame count (some webm/mp4 files), it decodes everything and samples afterwards. |
| `video_info` | Resolution, fps and duration, for display |
| `ActionModel` (dataclass) | Wraps one trained model: `name`, `kind` (`"transfer"` or `"cnn3d"`), `labels`, frames, sizes. `predict_frames(bgr_frames)` preprocesses for that model kind and returns probabilities. `predict_video(path)` = `read_frames` + `predict_frames`. `topk()`. |
| `labels_101()` / `labels_25()` | Read `labels.json` / `labels_25.json`. If missing, they rebuild the lists exactly as the notebook does (sorted CSV labels; `random.Random(42).sample(..., 25)`). |
| `get_backbone()` | Builds EfficientNetV2-B0 once and shares it between the transfer models |
| `MODEL_SPECS` / `available_models()` | Maps display names to model files and kinds; only the files that exist are offered |
| `load_action_model(name)` | Loads the `.keras` file and builds a compiled `tf.function` with a fixed input shape. For transfer models: `backbone(clip)` → head. For the 3D CNN: the 128 → center 112 crop path. It then runs one dummy prediction, so the first real prediction isn't slowed by tracing. |
| `test_split_df()` | Rebuilds the group-wise test split (groups 1–7), used for the app's "test-set samples" tab |

## 12. `app.py`: the Streamlit application

**Startup**
- `st.set_page_config(layout="wide")`.
- `@st.cache_resource get_model(name)` loads each model **once per server process** and shares it across browser sessions.
- `@st.cache_data get_test_df()` caches the test-split table.
- Helpers:
  - `top_chart(top)` draws an Altair horizontal bar chart of the top-k probabilities, with the winner highlighted.
  - `frame_strip(frames)` shows 8 of the 16 frames the model saw.

**Sidebar**
- A model selector, listing only the models found in `models/`.
- A model description, and test top-1/top-5 read from `config.json` (101 classes) or `benchmark_25_classes.csv` (25-class models).
- An expandable list of the recognised actions.

**Tab 1: Live webcam (`streamlit-webrtc`)**
- `webrtc_streamer(mode=SENDRECV)`: the browser sends camera frames to the Python server, which sends back annotated frames. A public STUN server is configured, so the app also works when it isn't on localhost.
- **`LiveProcessor(VideoProcessorBase)`**:
  - `recv(frame)` runs for every camera frame. Every `window_s / 16` seconds it appends a downsized copy (320 px wide) to a `deque(maxlen=16)`. The buffer therefore always holds 16 frames spread over the last `window_s` seconds, which mirrors how training clips were sampled.
  - It draws a black banner on the frame, showing either the current top label and its probability or "buffering… x%", plus a progress bar for how full the buffer is.
  - A **background thread** (`_worker`) wakes up every `every_s` seconds, copies the buffer, runs `predict_frames`, and applies **exponential smoothing**: `p = s × p_old + (1 − s) × p_new`. Inference never blocks the video. A lock protects the shared state.
  - `on_ended()` stops the thread.
- **Sliders:**
  - Temporal window, 2–10 s, default 5 s (training clips have a median of 6.4 s).
  - Prediction interval, default 0.5 s.
  - Smoothing, default 0.5.
  - Slider changes are pushed into the running processor without restarting the stream.
- While the stream plays, a polling loop refreshes the top-5 chart and the inference latency every 0.4 s.
- **Webcam mode** (a sidebar toggle, on by default). `core.class_mask(labels, core.WEBCAM_CLASSES)` builds a boolean mask of the 38 indoor-feasible actions. `core.restrict(probs, mask)` zeroes the other classes and renormalises. The mask is applied in the live worker before smoothing, and to uploaded videos. For a 25-class model, only the overlapping classes (11) are kept; if none overlap, everything is allowed.
- **Video quality** (also in `webrtc_patch.py`). The picture makes a round trip: browser → server → label drawn → re-encoded → browser.
  - **Uplink:** measured with Chrome `getStats`, the browser sent only ~350–650 kbps and downscaled 720p to 960×540 (`qualityLimitationReason: bandwidth`), because its bandwidth estimate towards aiortc starts low. The patch adds `x-google-min/start/max-bitrate` (1.5/3/8 Mbps) to the video `fmtp` lines of aiortc's SDP answer, and Chrome then sends the full 1280×720 with no limitation.
  - **Downlink:** aiortc's encoder default is raised from 0.5 Mbps (cap 1.5) to 3 Mbps (cap 8).
  - A **Camera resolution** select box (720p / 540p / 480p) lets you trade sharpness for smoothness. It is display-only: the model always sees 224×224.
- **`import webrtc_patch`** (`webrtc_patch.py`): a fix for the live stream hanging at "connecting" while the camera preview works.
  - Recent `cryptography` wheels bundle OpenSSL 3.5+, which speaks DTLS 1.3 and adds a ~1.2 KB post-quantum key share (X25519MLKEM768) to the handshake.
  - The DTLS ClientHello becomes one ~1650-byte record. aiortc reads OpenSSL's output in 1500-byte chunks, so it **splits the record in two**. The second chunk doesn't start with a DTLS content-type byte, so the peer drops it, and the handshake times out.
  - The patch makes aiortc offer only classic ECDHE groups (X25519, P-256), so the ClientHello is ~290 bytes. It also drains every queued datagram on each flush.
  - Verified with an aiortc↔aiortc loopback and in headless Chrome 155 with a fake camera. Before the patch: `DTLS handling timeout` → `failed`. After: `connected`, with frames classified live.

**Tab 2: Upload video**
- `file_uploader` accepts mp4/avi/mov/mkv/webm/m4v. The upload is written to a temp file, because OpenCV needs a path.
- It shows the video (formats the browser can play), the resolution, fps and duration, the prediction with confidence, the top-5 chart, the processing time and the frames the model saw.
- **"Compare all available models"** runs every model on the same clip and shows the results in a table. 25-class models can only answer with one of their 25 classes.

**Tab 3: Test-set samples**
Pick a class, or choose random. The app draws a clip from the **held-out test groups**, classifies it, and shows the true vs predicted label (✅/❌), the frames and the top-5 chart.

**Tab 4: Model report**
Test metrics from `config.json`, the benchmark table, and the saved figures (benchmark, curves, per-class F1, confusion matrix) in expanders.

**Run it**
```bash
cd action_recognition && source .venv/bin/activate && streamlit run app.py
```

# Human Action Recognition on UCF101

This project looks at a short video and says what the person is doing, such as *Archery*, *Typing* or *PushUps*. It knows 101 actions.

**Project workers:** Bikin Shrestha and Nayan Chimariya, MTech AI 2026

## What we did

1. **Took the data.** We used UCF101: 13,320 short videos of 101 actions, after removing mislabelled duplicates.
2. **Split it fairly.** Many clips are cut from the same long video. We kept those together, so the model is tested on videos it has never seen.
3. **Prepared the videos.** From each video we took 16 frames, made them small (112×112) and fixed the colours.
4. **Fine-tuned a model.** We took R(2+1)D-18, which had already learned from the large Kinetics-400 video dataset. We kept its early layers and trained the later layers on our 101 actions.
5. **Tested it.** We checked it on 3,783 test videos.

## Result

| Measure | Score |
|---|---|
| Top-1 (first guess is correct) | **91.65%** |
| Top-5 (correct answer is in the first five guesses) | **98.28%** |

The model was trained for 3 epochs. It finds similar actions hardest, for example *CricketShot* and *CricketBowling*.

## How to run

1. Download [UCF101 from Kaggle](https://www.kaggle.com/datasets/matthewjansen/ucf101-action-recognition) into `data/`. The notebook also needs our cleaned lists in `data/cleaned/` (`train.csv`, `val.csv`, `test.csv`), which are not stored in Git.
2. Install the packages: `uv pip install -r requirements.txt`
3. Open `AR_ft_pt.ipynb` and run all cells. Training takes about 45 minutes on an Apple M4 Pro.

## Files

| File | What it is |
|---|---|
| `AR_ft_pt.ipynb` | The PyTorch notebook: data processing, training, testing and prediction |
| `action_recognition.ipynb` | Our earlier TensorFlow notebook |
| `app.py` | Streamlit web app, which uses the TensorFlow models |
| `PROJECT_REPORT.md` | Full report on the TensorFlow work |

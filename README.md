# 🏏 Indian Cricket Players Face Recognition System

A complete, dynamic, end-to-end **Machine Learning & Computer Vision** system that recognizes **any registered Indian cricket player** (current, former, legendary, men's and women's) from uploaded photographs — including **multi-player group photos** and **Unknown Person rejection**.

> **Zero hardcoded player lists.** Every player identity is discovered automatically from dataset folders or enrolled dynamically through the Streamlit web app or CLI — no neural network retraining required!

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["Dataset Sources\n(Kaggle / Wikimedia / ZIP)"] --> B["01_collect_dataset.py\nAuto-organize & License Log"]
    B --> C["02_preprocess_and_split.py\nValidate, dHash Dedup & Split"]
    C --> D["03_build_database.py\nRetinaFace/MTCNN + ArcFace/FaceNet"]
    D --> E["models/face_db.npz\nSearchable Embedding DB"]
    C --> F["04_evaluate.py\nThreshold Calibration & Metrics"]
    E --> F
    F --> G["models/threshold_config.json\n& reports/*.png"]
    E --> H["app.py (Streamlit)\nMulti-Face Recognition UI"]
    G --> H
```

---

## 📁 Project Folder Structure

```text
indian-cricket-face-recognition/
├── app.py                        # Modern Streamlit web interface (5 tabs)
├── config.py                     # Central paths, model defaults & thresholds
├── requirements.txt              # Python 3.10–3.12 compatible dependencies
├── README.md                     # This complete beginner-friendly guide
├── notebooks/
│   └── colab_pipeline.ipynb      # Ready-to-run Google Colab notebook
├── src/
│   ├── utils.py                  # Name normalization, SHA-256/dHash, image I/O
│   ├── dataset_collector.py      # Kaggle, Wikidata/Wikimedia Commons & ZIP collector
│   ├── preprocessing.py          # Validation, deduplication & leakage-free splitter
│   ├── detector.py               # Multi-face detector (RetinaFace / MTCNN / SSD / OpenCV)
│   ├── embedder.py               # ArcFace / FaceNet512 / FaceNet embeddings (DeepFace)
│   ├── database.py               # Dynamic face embedding DB (.npz + JSON + CSV)
│   ├── recognizer.py             # Cosine matcher + unknown rejection + bounding boxes
│   └── evaluate.py               # Closed/open-set metrics, confusion matrix & threshold calibration
├── scripts/
│   ├── 01_collect_dataset.py     # Step 1 CLI: collect & organize dataset
│   ├── 02_preprocess_and_split.py# Step 2 CLI: clean, deduplicate & split
│   ├── 03_build_database.py      # Step 3 CLI: extract embeddings & build face DB
│   ├── 04_evaluate.py            # Step 4 CLI: calibrate threshold & evaluate on test set
│   └── 05_predict.py             # Step 5 CLI: recognize faces in any photo
├── tests/
│   └── test_pipeline.py          # Unit tests (no GPU / weights download required)
├── data/
│   ├── raw/                      # Organized raw images: data/raw/<player_key>/
│   ├── unknown_raw/              # Optional non-player photos for unknown calibration
│   ├── processed/                # Optional single-face cropped portraits
│   ├── splits/                   # train/, val/, test/, unknown_val/, unknown_test/ + manifest.csv
│   └── licenses/                 # Attribution & source logs (always keep!)
├── models/                       # face_db.npz, face_db_meta.json, players.csv, threshold_config.json
├── reports/                      # Real computed evaluation metrics & PNG plots
└── outputs/                      # Annotated predictions saved by CLI
```

---

## ⚙️ Installation & Environment Setup (VS Code)

Use **Python 3.10 or 3.11** inside a dedicated virtual environment so `tensorflow`, `deepface`, `opencv-python`, and `numpy` versions stay clean and compatible.

### Windows (PowerShell)
```powershell
cd path\to\indian-cricket-face-recognition
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux
```bash
cd path/to/indian-cricket-face-recognition
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Using Google Colab?** Open [notebooks/colab_pipeline.ipynb](notebooks/colab_pipeline.ipynb) in Colab, switch Runtime to **T4 GPU** (optional but much faster), and run cells top to bottom.

---

## 📊 Step 1: Dataset Collection (Dynamic & License-Aware)

This project supports **three complementary sources** that automatically merge into `data/raw/<player_key>/` while removing exact duplicate images across sources:

### Option A — Public Kaggle Datasets
1. Create a Kaggle API token: Kaggle → **Account Settings** → **API** → **Create New Token** (downloads `kaggle.json`).
2. Save `kaggle.json` to:
   - Windows: `C:\Users\<YourName>\.kaggle\kaggle.json`
   - macOS/Linux: `~/.kaggle/kaggle.json` (`chmod 600 ~/.kaggle/kaggle.json`)
3. Inspect the curated list of real public Kaggle datasets:
   ```bash
   python scripts/01_collect_dataset.py --list-kaggle
   ```
   Currently listed datasets include:
   - `hiteshsoneji/indian-cricketers-image-dataset` (15 top Indian players from the 2019 World Cup)
   - `shilpeeprasad/indian-cricketers-image-dataset` (Indian men & women cricketers)
   - `shayanriyaz/cricket-legends-image-dataset` (includes Sachin Tendulkar, Kapil Dev, Rahul Dravid, Sunil Gavaskar, MS Dhoni, Virat Kohli, plus international legends)
   - `nageshsingh/cricket-players-faces` (~70 international players — great for Indian subset or putting non-Indian players in `data/unknown_raw/` for open-set calibration!)
4. Download and auto-organize them:
   ```bash
   python scripts/01_collect_dataset.py --kaggle-all
   ```

### Option B — Wikidata + Wikimedia Commons (Current, Former & Legendary Cricketers)
Want dozens or hundreds of Indian cricketers (including legends and women's team players) with explicit open licenses?
```bash
python scripts/01_collect_dataset.py --wikimedia --max-players 150 --max-images 10
```
- Queries **Wikidata SPARQL** dynamically for Indian cricketers (no hardcoded list!).
- Downloads openly licensed photos from Wikimedia Commons respecting rate limits.
- Automatically records every file's **license, artist, and source URL** in `data/licenses/wikimedia_manifest.csv`.

### Option C — Google Dataset Search / Custom ZIPs or Folders
Downloaded any dataset ZIP from Google Dataset Search, Roboflow, Mendeley, or university archives?
```bash
python scripts/01_collect_dataset.py --zip path/to/dataset.zip --tag my_source
python scripts/01_collect_dataset.py --folder path/to/extracted_folder --tag custom
```
If a dataset mixes international and Indian players, filter cleanly using `--filter-players`:
```bash
python scripts/01_collect_dataset.py --zip cricket_world.zip --filter-players "Virat Kohli" "Smriti Mandhana" "Kapil Dev"
```

### Licensing & Ethics Reminder
- Always check each Kaggle dataset's license terms before redistributing images or trained artifacts.
- Do not redistribute raw copyrighted photos in public GitHub repos (`.gitignore` already excludes `data/raw/*`).
- Keep `data/licenses/` attribution logs intact for Wikimedia Commons images.

---

## 🧹 Step 2: Preprocessing & Leakage-Free Splitting

```bash
python scripts/02_preprocess_and_split.py --min-images 5
```

What this script does (and why each step matters):
1. **Image validation** — skips corrupt files and tiny thumbnails (`< 64×64` px).
2. **Global deduplication** — removes exact duplicates (SHA-256) AND near-duplicates (64-bit perceptual **dHash**, catching resized/recompressed copies of the same photo) **before splitting** so no photo leaks between train and test.
3. **Optional face cropping** — pass `--crop-faces --detector retinaface` to save padded single-face crops into `data/processed/`. Multi-face photos are never guessed blindly during training label assignment.
4. **Open-set holdout identities** — automatically sets aside ~15% of entire players (plus any images you place in `data/unknown_raw/`) into `unknown_val` and `unknown_test` so the threshold calibration measures true strangers, not just registered players!
5. **Manifest creation** — writes `data/splits/manifest.csv` tracking every image's split, hash, dimensions, and sharpness.

---

## 🧠 Step 3: Feature Extraction & Dynamic Face Database

```bash
python scripts/03_build_database.py --model ArcFace --detector retinaface
```

How this works in beginner-friendly terms:
- Instead of training a fragile CNN from scratch on 30 photos per player, we use a **pre-trained deep face recognition model** (**ArcFace** or **FaceNet512** / **FaceNet**) trained on millions of faces.
- For every detected face, the model converts it into a **512-number fingerprint (embedding)** normalized to length 1 (`L2-normalized`).
- Two photos of the same player (even from different angles, jerseys, or ages!) have embeddings pointing in a very similar direction — measured by **cosine similarity** (dot product from `-1` to `+1`).
- All embeddings are saved in `models/face_db.npz` with player metadata in `models/face_db_meta.json` and `models/players.csv`.

### Adding a New Player Later (Zero Retraining!)
From the CLI:
```bash
python scripts/03_build_database.py --enroll-player "Rinku Singh" --enroll-folder path/to/rinku_photos
```
Or directly inside the Streamlit app's **➕ Enroll New Player** tab!

### Optional Final Deployment DB
After verifying accuracy on the holdout test split in Step 4, you can optionally rebuild using all images in `data/raw/` (never do this *before* Step 4 evaluation!):
```bash
python scripts/03_build_database.py --use-all-raw --model ArcFace --detector retinaface
```

---

## 📈 Step 4: Evaluation & Unknown-Person Threshold Calibration

```bash
python scripts/04_evaluate.py --strategy hybrid --margin 0.05
```

This script computes **real, honest, leakage-free metrics** (nothing is ever fabricated):
- **Validation split (`val` + `unknown_val`)**: sweeps cosine thresholds from `0.05` to `0.95`, plots **FAR (False Acceptance Rate)** vs. **FRR (False Rejection Rate)** vs. **Balanced Accuracy**, computes **EER** and **ROC AUC**, and saves the optimal threshold to `models/threshold_config.json`.
- **Test split (`test` + `unknown_test`)**: never touched during calibration! Reports:
  - **Closed-set metrics** (registered player vs. registered player): Accuracy, Macro Precision, Macro Recall, Macro F1, Weighted F1
  - **Open-set metrics** (including `unknown` as a real class!): Accuracy, Macro F1, Test FAR, Test FRR
- Generates three diagnostic plots in `reports/`:
  - `threshold_calibration.png`
  - `similarity_distribution.png`
  - `confusion_matrix.png`

---

## 🖥️ Step 5: Run the Web App or CLI Predictor

### Launch the Streamlit Web Application
```bash
streamlit run app.py
```
Features:
- **🔍 Identify Players**: upload solo or multi-player group photos, view original vs. annotated bounding boxes, download annotated PNG, inspect cropped face cards, similarity progress bars, top-5 candidates, and clear **Unknown Person** rejection badges with explanation reasons.
- **➕ Enroll New Player**: add brand-new players or more photos of existing players directly in the browser.
- **🗂️ Database Explorer**: search/filter all registered players, inspect embedding counts, remove players cleanly.
- **📊 Evaluation Report**: view actual computed metrics and plots from `reports/`.
- **📘 Quick Guide**: in-app reference.

### Run from Command Line
```bash
python scripts/05_predict.py --image path/to/group_photo.jpg --output outputs/result.jpg
```

---

## 🧪 Running Unit Tests

Verify naming, deduplication, dataset merging, leakage-free splitting, dynamic database persistence, cosine recognition, unknown-person rejection, and threshold calibration (runs in seconds without needing DeepFace weights):

```bash
python -m unittest discover -s tests -v
```
*(Or `pytest -v` once `pytest` is installed.)*

---

## 🛠️ Troubleshooting

| Issue | Solution |
| --- | --- |
| `module 'cv2' has no attribute 'CascadeClassifier'` | You have OpenCV 5.x installed. Run `pip install "opencv-python>=4.8.0,<5.0.0"` inside your virtual environment, or select `retinaface`/`mtcnn` detector. |
| Keras/TensorFlow import error in DeepFace | Ensure `tf-keras>=2.15.0` is installed and `numpy<2.1.0`. |
| First run is slow | DeepFace downloads pre-trained weights (ArcFace / FaceNet / RetinaFace) once and caches them in `~/.deepface/weights/`. Subsequent runs are fast. |
| Kaggle download fails with `401` / missing credentials | Verify `kaggle.json` exists in `~/.kaggle/` and matches an active Kaggle account. |
| Too many false "Unknown Person" labels | Lower the threshold slider slightly in the Streamlit sidebar, add 5–10 varied clear solo photos per player, or recalibrate via `scripts/04_evaluate.py`. |
| Strangers are falsely matched as a player | Increase the threshold or ambiguity margin, and add more diverse non-player images into `data/unknown_raw/` before running Steps 2 & 4. |
| Multi-player group photo misses small faces | Lower **Min Face Size (px)** and **Min Detection Confidence** in the sidebar and choose the `retinaface` detector backend. |

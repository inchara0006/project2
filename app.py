"""
Streamlit Web Application for the Indian Cricket Players Face Recognition System.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from PIL import Image

from config import (
    DEFAULT_CONFUSION_MATRIX_PATH,
    DEFAULT_DB_META_PATH,
    DEFAULT_DB_PATH,
    DEFAULT_DETECTION_CONFIDENCE,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EVAL_REPORT_PATH,
    DEFAULT_MARGIN,
    DEFAULT_MATCH_STRATEGY,
    DEFAULT_SIM_DIST_PATH,
    DEFAULT_THRESHOLD_CONFIG_PATH,
    DEFAULT_THRESHOLD_CURVE_PATH,
    DEFAULT_TOP_K,
    MIN_FACE_SIZE,
    MODELS_DIR,
    SUPPORTED_DETECTOR_BACKENDS,
    SUPPORTED_EMBEDDING_MODELS,
    ensure_directories,
)
from src.database import FaceDatabase
from src.detector import FaceDetector
from src.embedder import FaceEmbedder
from src.recognizer import FaceRecognizer, load_calibrated_threshold
from src.utils import bgr_to_rgb, load_image_from_bytes_bgr, load_json

# ---------------------------------------------------------------------------
# Page setup & modern cricket-inspired CSS theme
# ---------------------------------------------------------------------------
ensure_directories()

st.set_page_config(
    page_title="Indian Cricket Players Face Recognition",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .hero-card {
        background: linear-gradient(135deg, #071933 0%, #0f3d73 52%, #156e3f 100%);
        padding: 1.75rem 2.1rem;
        border-radius: 18px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 30px rgba(7, 25, 51, 0.22);
        border-left: 6px solid #ff9933;
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.98rem;
        opacity: 0.92;
        margin-top: 0.45rem;
        margin-bottom: 0.95rem;
    }
    .stat-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.65rem;
    }
    .stat-pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        backdrop-filter: blur(6px);
        padding: 0.32rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        color: #f8fafc;
    }
    .face-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 0.9rem;
        margin-bottom: 0.9rem;
    }
    .badge-match {
        display: inline-block;
        background: #dcfce7;
        color: #166534;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.35rem;
    }
    .badge-unknown {
        display: inline-block;
        background: #fee2e2;
        color: #991b1b;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.35rem;
    }
    .badge-detect {
        display: inline-block;
        background: #dbeafe;
        color: #1e40af;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.35rem;
    }
    .kpi-note {
        font-size: 0.85rem;
        color: #475569;
    }
    .feature-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        height: 100%;
    }
    .feature-box h4 {
        margin: 0 0 0.35rem 0;
        font-size: 1rem;
        color: #0f172a;
    }
    .feature-box p {
        margin: 0;
        font-size: 0.87rem;
        color: #475569;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embedder(model_name: str) -> FaceEmbedder:
    return FaceEmbedder(model_name=model_name)


@st.cache_resource(show_spinner=False)
def get_detector(backend: str, min_face_size: int, min_confidence: float) -> FaceDetector:
    return FaceDetector(
        backend=backend,
        min_face_size=min_face_size,
        min_confidence=min_confidence,
    )


def load_player_profiles() -> dict[str, dict]:
    profiles_path = MODELS_DIR / "player_profiles.json"
    if not profiles_path.exists():
        return {}
    try:
        return load_json(profiles_path)
    except Exception:
        return {}


def load_all_india_catalog() -> list[dict]:
    catalog_path = MODELS_DIR / "all_india_players.json"
    if not catalog_path.exists():
        return []
    try:
        return load_json(catalog_path)
    except Exception:
        return []


def load_active_database() -> FaceDatabase | None:
    if not DEFAULT_DB_PATH.exists():
        return None
    try:
        return FaceDatabase.load(DEFAULT_DB_PATH, DEFAULT_DB_META_PATH)
    except Exception as exc:
        st.error(f"Could not load face database: {exc}")
        return None


def encode_image_png_bytes(image_bgr) -> bytes:
    rgb = bgr_to_rgb(image_bgr)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Load database & sidebar configuration
# ---------------------------------------------------------------------------
db = load_active_database()
player_profiles = load_player_profiles()
india_catalog = load_all_india_catalog()
active_model = db.model_name if db is not None else DEFAULT_EMBEDDING_MODEL
cal_thr, cal_margin, cal_strategy = load_calibrated_threshold(active_model, DEFAULT_THRESHOLD_CONFIG_PATH)

def _check_deepface_available() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("deepface") is not None
    except Exception:
        return False

def _check_engine_label(model_name: str, db_loaded: bool) -> str:
    if model_name.lower() == "sface":
        from config import SFACE_MODEL_PATH, YUNET_MODEL_PATH
        if SFACE_MODEL_PATH.exists() and YUNET_MODEL_PATH.exists():
            return "Ready • YuNet + SFace" if db_loaded else "YuNet + SFace Ready"
    try:
        import importlib.util
        if importlib.util.find_spec("deepface") is not None:
            return f"DeepFace ({model_name}) Ready"
    except Exception:
        pass
    return "Detection Preview"

has_deepface = _check_deepface_available()
if db is not None and india_catalog:
    unique_total = len({r.get("display_name", "") for r in india_catalog if r.get("display_name")})
    num_players_label = f"{db.num_players} Face Ready / {unique_total:,} India Profiles"
elif db is not None:
    num_players_label = f"{db.num_players} Players Ready"
else:
    num_players_label = "0 Players"
model_label = f"{active_model} ({db.embedding_dim}-d)" if (db is not None and db.embedding_dim) else active_model
engine_label = _check_engine_label(active_model, db is not None and db.num_players > 0)

st.markdown(
    f"""
    <div class="hero-card">
        <p class="hero-title">🏏 Indian Cricket Players Face Recognition System</p>
        <p class="hero-sub">
            Dynamic multi-face recognition powered by DeepFace (ArcFace / FaceNet), RetinaFace / MTCNN,
            and calibrated cosine similarity with Unknown Person rejection.
        </p>
        <div class="stat-row">
            <span class="stat-pill">👥 {num_players_label}</span>
            <span class="stat-pill">🧠 {model_label}</span>
            <span class="stat-pill">🎯 Threshold {cal_thr:.2f}</span>
            <span class="stat-pill">⚙️ {engine_label}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Recognition Settings")

    if db is not None:
        st.success(f"Database loaded: **{db.num_players} players** ({db.num_embeddings} embeddings)")
        st.caption(f"Embedding model: `{db.model_name}` ({db.embedding_dim}-d)")
    else:
        st.warning("No face database found yet.")
        st.caption("Enroll players in the **Enroll New Player** tab or run `scripts/03_build_database.py`.")

    default_det_idx = (
        SUPPORTED_DETECTOR_BACKENDS.index(db.detector_backend)
        if db is not None and db.detector_backend in SUPPORTED_DETECTOR_BACKENDS
        else 0
    )
    detector_backend = st.selectbox(
        "Face Detector Backend",
        options=list(SUPPORTED_DETECTOR_BACKENDS),
        index=default_det_idx,
        help="RetinaFace is most accurate for group/angled photos. OpenCV is fastest with zero extra downloads.",
    )

    strategy_options = ["hybrid", "centroid", "topk", "max"]
    strategy_idx = strategy_options.index(cal_strategy) if cal_strategy in strategy_options else 0
    match_strategy = st.selectbox(
        "Matching Strategy",
        options=strategy_options,
        index=strategy_idx,
        help="Hybrid combines centroid stability with top-k pose/age flexibility.",
    )

    cosine_threshold = st.slider(
        "Unknown Rejection Threshold (Cosine Similarity)",
        min_value=0.10,
        max_value=0.90,
        value=float(max(0.10, min(0.90, cal_thr))),
        step=0.01,
        help="Faces scoring below this threshold are labeled 'Unknown Person'. Calibrate via scripts/04_evaluate.py.",
    )

    ambiguity_margin = st.slider(
        "Ambiguity Margin (Top-1 minus Top-2)",
        min_value=0.00,
        max_value=0.25,
        value=float(max(0.00, min(0.25, cal_margin))),
        step=0.01,
        help="Rejects ambiguous matches when two players have very close similarity scores.",
    )

    min_face_size = st.slider("Min Face Size (px)", min_value=24, max_value=160, value=MIN_FACE_SIZE, step=4)
    min_det_conf = st.slider(
        "Min Detection Confidence",
        min_value=0.50,
        max_value=0.99,
        value=DEFAULT_DETECTION_CONFIDENCE,
        step=0.01,
    )

    if DEFAULT_THRESHOLD_CONFIG_PATH.exists():
        st.info(f"Using calibrated threshold `{cal_thr:.3f}` from `threshold_config.json`.")
    else:
        st.caption("Default threshold active. Run `scripts/04_evaluate.py` to calibrate on your dataset.")


# ---------------------------------------------------------------------------
# Main navigation tabs
# ---------------------------------------------------------------------------
tab_identify, tab_enroll, tab_db, tab_eval, tab_guide = st.tabs(
    [
        "🔍 Identify Players",
        "➕ Enroll New Player",
        "🗂️ Database Explorer",
        "📊 Evaluation Report",
        "📘 Quick Guide",
    ]
)


# ---------------------------------------------------------------------------
# TAB 1: IDENTIFY PLAYERS (SINGLE & MULTI-FACE)
# ---------------------------------------------------------------------------
with tab_identify:
    st.subheader("Upload a Photograph to Recognize Indian Cricket Players")
    st.write(
        "Supports **solo portraits** and **multi-player group/team photos**. "
        "Any unregistered face or low-confidence match is labeled **Unknown Person**."
    )

    uploaded = st.file_uploader(
        "Choose an image file (JPG, JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        key="identify_uploader",
    )

    if uploaded is None:
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            st.markdown(
                """
                <div class="feature-box">
                    <h4>👥 Multi-Face Recognition</h4>
                    <p>Upload solo portraits or full team photos. Every face gets its own bounding box, crop card, and similarity score.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with fc2:
            st.markdown(
                """
                <div class="feature-box">
                    <h4>🌍 Any Number of Players</h4>
                    <p>Zero hardcoded player lists. Dynamically enroll current, former, or legendary Indian cricketers directly in the browser.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with fc3:
            st.markdown(
                """
                <div class="feature-box">
                    <h4>🛡️ Unknown Person Rejection</h4>
                    <p>Calibrated cosine similarity threshold and ambiguity margin prevent false guesses on unregistered faces.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if uploaded is not None:
        raw_bytes = uploaded.read()
        try:
            image_bgr = load_image_from_bytes_bgr(raw_bytes)
        except Exception as exc:
            st.error(f"Could not decode uploaded image: {exc}")
            st.stop()

        if db is None or db.num_players == 0:
            st.warning(
                "No players are registered in the database yet — running **Face Detection Preview** only. "
                "Add players via the **Enroll New Player** tab or run the dataset pipeline (`scripts/01` → `03`) "
                "to enable player identity matching."
            )
            preview_backend = detector_backend if has_deepface else "opencv"
            try:
                detector = get_detector(preview_backend, min_face_size, min_det_conf)
                faces = detector.detect(image_bgr)
                preview_bgr = image_bgr.copy()
                for idx, face in enumerate(faces, start=1):
                    x, y, w, h = face.box
                    cv2.rectangle(preview_bgr, (x, y), (x + w, y + h), (235, 130, 35), 3)
                    cv2.putText(
                        preview_bgr,
                        f"Face {idx}",
                        (x, max(22, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (235, 130, 35),
                        2,
                        cv2.LINE_AA,
                    )
                col_o, col_p = st.columns(2)
                with col_o:
                    st.markdown("**Original Image**")
                    st.image(bgr_to_rgb(image_bgr), use_container_width=True)
                with col_p:
                    st.markdown(f"**Detected Faces ({len(faces)}) — Backend: `{preview_backend}`**")
                    st.image(bgr_to_rgb(preview_bgr), use_container_width=True)
                if faces:
                    f_cols = st.columns(min(4, len(faces)))
                    for idx, face in enumerate(faces):
                        with f_cols[idx % len(f_cols)]:
                            st.markdown('<span class="badge-detect">DETECTED FACE</span>', unsafe_allow_html=True)
                            st.image(bgr_to_rgb(face.crop_bgr), caption=f"Face #{idx + 1}", use_container_width=True)
            except Exception as exc:
                st.error(f"Face detection preview failed: {exc}")
                st.image(bgr_to_rgb(image_bgr), caption="Uploaded Image", use_container_width=True)
        else:
            with st.spinner(f"Detecting faces ({detector_backend}) and matching against {db.num_players} registered players ..."):
                try:
                    detector = get_detector(detector_backend, min_face_size, min_det_conf)
                    embedder = get_embedder(db.model_name)
                    recognizer = FaceRecognizer(
                        database=db,
                        cosine_threshold=cosine_threshold,
                        margin=ambiguity_margin,
                        strategy=match_strategy,
                        top_k=DEFAULT_TOP_K,
                    )
                    results, annotated_bgr = recognizer.recognize_image(
                        image_bgr, detector=detector, embedder=embedder, top_n=5
                    )
                except Exception as exc:
                    st.error(f"Recognition failed: {exc}")
                    st.stop()

            known_count = sum(1 for r in results if r.is_known)
            unknown_count = len(results) - known_count

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Faces Detected", len(results))
            c2.metric("Players Identified", known_count)
            c3.metric("Unknown Persons", unknown_count)
            c4.metric("Threshold Used", f"{cosine_threshold:.2f}")

            col_orig, col_ann = st.columns(2)
            with col_orig:
                st.markdown("**Original Image**")
                st.image(bgr_to_rgb(image_bgr), use_container_width=True)
            with col_ann:
                st.markdown("**Annotated Recognition Result**")
                st.image(bgr_to_rgb(annotated_bgr), use_container_width=True)
                st.download_button(
                    label="⬇️ Download Annotated Image",
                    data=encode_image_png_bytes(annotated_bgr),
                    file_name=f"recognized_{Path(uploaded.name).stem}.png",
                    mime="image/png",
                )

            st.divider()
            st.subheader("Detected Faces Breakdown")

            if not results:
                st.info(
                    "No faces were detected. Try lowering **Min Face Size**, lowering "
                    "**Min Detection Confidence**, or switching the detector backend in the sidebar."
                )
            else:
                cols_per_row = min(3, max(1, len(results)))
                grid_cols = st.columns(cols_per_row)
                for idx, res in enumerate(results):
                    with grid_cols[idx % cols_per_row]:
                        badge_html = (
                            '<span class="badge-match">✓ REGISTERED PLAYER</span>'
                            if res.is_known
                            else '<span class="badge-unknown">? UNKNOWN PERSON</span>'
                        )
                        st.markdown(badge_html, unsafe_allow_html=True)

                        profile = player_profiles.get(res.player_key, {}) if res.is_known else {}
                        ref_path = Path(profile.get("local_image_path", "")) if profile.get("local_image_path") else None

                        if res.face is not None and ref_path is not None and ref_path.exists():
                            ic1, ic2 = st.columns(2)
                            with ic1:
                                st.image(bgr_to_rgb(res.face.crop_bgr), caption="Detected Face", use_container_width=True)
                            with ic2:
                                st.image(str(ref_path), caption="Reference Photo", use_container_width=True)
                        elif res.face is not None:
                            crop_rgb = bgr_to_rgb(res.face.crop_bgr)
                            st.image(crop_rgb, use_container_width=True)

                        st.markdown(f"### {res.display_name}")
                        sim_clamped = max(0.0, min(1.0, float(res.similarity)))
                        st.progress(sim_clamped, text=f"Similarity: {res.similarity:.3f}")

                        if profile:
                            meta_bits = []
                            if profile.get("position"):
                                meta_bits.append(f"**Role:** {profile['position']}")
                            if profile.get("gender"):
                                meta_bits.append(f"**Category:** {profile['gender']}")
                            if profile.get("battingstyle"):
                                meta_bits.append(f"**Batting:** {profile['battingstyle']}")
                            if profile.get("bowlingstyle"):
                                meta_bits.append(f"**Bowling:** {profile['bowlingstyle']}")
                            if profile.get("dateofbirth"):
                                meta_bits.append(f"**DOB:** {profile['dateofbirth']}")
                            if meta_bits:
                                st.markdown("  \n".join(meta_bits))

                        st.caption(res.reason)
                        if res.top_matches:
                            with st.expander("Top Candidate Scores"):
                                cand_df = pd.DataFrame(res.top_matches)[["display_name", "similarity"]]
                                cand_df.columns = ["Player", "Cosine Similarity"]
                                st.dataframe(cand_df, hide_index=True, use_container_width=True)


# ---------------------------------------------------------------------------
# TAB 2: DYNAMIC PLAYER ENROLLMENT (NO HARDCODING!)
# ---------------------------------------------------------------------------
with tab_enroll:
    st.subheader("Register a New Player (or Add More Photos)")
    st.write(
        "Add **any** Indian cricket player dynamically without modifying code or retraining a neural network. "
        "Upload 3–10 clear, single-face photos from different angles/lighting for best accuracy."
    )

    with st.form("enroll_form", clear_on_submit=False):
        player_name = st.text_input("Player Full Name", placeholder="e.g., Yashasvi Jaiswal")
        enroll_model = st.selectbox(
            "Embedding Model (used only when creating a new DB)",
            options=list(SUPPORTED_EMBEDDING_MODELS),
            index=SUPPORTED_EMBEDDING_MODELS.index(active_model)
            if active_model in SUPPORTED_EMBEDDING_MODELS
            else 0,
            disabled=db is not None,
        )
        enroll_files = st.file_uploader(
            "Upload single-face photos of this player",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="enroll_uploader",
        )
        allow_largest_face = st.checkbox(
            "If a photo has multiple faces, enroll the largest face (not recommended for group photos)",
            value=False,
        )
        submitted = st.form_submit_button("Add Player to Face Database")

    if submitted:
        if not player_name.strip():
            st.error("Please enter the player's name.")
        elif not enroll_files:
            st.error("Please upload at least one image.")
        else:
            target_db = db if db is not None else FaceDatabase(model_name=enroll_model, detector_backend=detector_backend)
            detector = get_detector(detector_backend, min_face_size, min_det_conf)
            embedder = get_embedder(target_db.model_name)

            new_embs = []
            new_sources = []
            skipped_msgs = []

            with st.spinner(f"Extracting embeddings for {player_name.strip()} ..."):
                for uf in enroll_files:
                    try:
                        img_bgr = load_image_from_bytes_bgr(uf.read())
                        faces = detector.detect(img_bgr)
                        if len(faces) == 0:
                            skipped_msgs.append(f"`{uf.name}` — no face detected")
                            continue
                        if len(faces) > 1 and not allow_largest_face:
                            skipped_msgs.append(f"`{uf.name}` — {len(faces)} faces detected (use solo portraits)")
                            continue
                        face = faces[0] if len(faces) == 1 else max(faces, key=lambda f: f.box[2] * f.box[3])
                        emb = embedder.embed_detected_face(img_bgr, face)
                        new_embs.append(emb)
                        new_sources.append(f"app_upload:{uf.name}")
                    except Exception as exc:
                        skipped_msgs.append(f"`{uf.name}` — error: {exc}")

            if not new_embs:
                st.error("Could not extract any usable face embeddings from the uploaded images.")
            else:
                p_key = target_db.add_embeddings(player_name.strip(), new_embs, source_paths=new_sources)
                target_db.save()
                st.success(
                    f"Added **{len(new_embs)}** embedding(s) for **{target_db.get_display_name(p_key)}**! "
                    f"Database now contains **{target_db.num_players} players** ({target_db.num_embeddings} total embeddings)."
                )
            if skipped_msgs:
                with st.expander(f"Skipped {len(skipped_msgs)} file(s)"):
                    for msg in skipped_msgs:
                        st.write("- " + msg)


# ---------------------------------------------------------------------------
# TAB 3: DATABASE EXPLORER
# ---------------------------------------------------------------------------
with tab_db:
    st.subheader("Indian Cricket Players Directory & Face Database")
    if (db is None or db.num_players == 0) and not india_catalog:
        st.info("The face database is currently empty.")
    else:
        if india_catalog:
            df_cat = pd.DataFrame(india_catalog)
            unique_names = int(df_cat["display_name"].nunique())
            face_ready_count = int(db.num_players) if db is not None else int((df_cat["status"] == "Face Ready").sum())
            placeholder_count = int((df_cat["status"] != "Face Ready").sum())

            meta_c1, meta_c2, meta_c3, meta_c4 = st.columns(4)
            meta_c1.metric("Total India CSV Rows", f"{len(df_cat):,}")
            meta_c2.metric("Unique Player Names", f"{unique_names:,}")
            meta_c3.metric("Face Recognition Active", f"{face_ready_count:,}")
            meta_c4.metric("CSV Placeholder Only", f"{placeholder_count:,}")

            st.info(
                f"All **{len(df_cat):,} Indian player records ({unique_names:,} unique names)** from your CSV are loaded below. "
                f"**{face_ready_count:,}** have real portrait photos and active **{active_model}** face embeddings. "
                f"The remaining **{placeholder_count:,}** rows only contain `placeholder.png` in the CSV (no face image to match); "
                "add a real photo for any of them in the **Enroll New Player** tab to activate face recognition."
            )

            df_players = df_cat.rename(
                columns={
                    "position": "Role",
                    "gender": "Category",
                    "battingstyle": "Batting",
                    "bowlingstyle": "Bowling",
                    "dateofbirth": "DOB",
                    "status": "Status",
                }
            ).sort_values(["Status", "display_name"])

            f1, f2, f3, f4 = st.columns([2, 1.2, 1, 1])
            with f1:
                search_q = st.text_input("Search player by name", placeholder="e.g., Virat, Smriti, Bumrah, Sachin ...")
            with f2:
                status_opts = ["All", "Face Ready", "No Photo in CSV"]
                status_filter = st.selectbox("Face Status", options=status_opts)
            with f3:
                roles = ["All"] + sorted([r for r in df_players["Role"].unique().tolist() if r])
                role_filter = st.selectbox("Filter by Role", options=roles)
            with f4:
                cats = ["All"] + sorted([c for c in df_players["Category"].unique().tolist() if c])
                cat_filter = st.selectbox("Filter by Category", options=cats)

            df_filtered = df_players.copy()
            if search_q.strip():
                df_filtered = df_filtered[
                    df_filtered["display_name"].str.contains(search_q.strip(), case=False, na=False)
                ]
            if status_filter != "All":
                df_filtered = df_filtered[df_filtered["Status"] == status_filter]
            if role_filter != "All":
                df_filtered = df_filtered[df_filtered["Role"] == role_filter]
            if cat_filter != "All":
                df_filtered = df_filtered[df_filtered["Category"] == cat_filter]

            st.caption(f"Showing **{len(df_filtered):,}** of **{len(df_players):,}** Indian player records.")
            display_cols = ["display_name", "Status", "Role", "Category", "Batting", "Bowling", "DOB"]
            st.dataframe(df_filtered[display_cols], hide_index=True, use_container_width=True)

            # Reference portrait preview gallery for Face Ready matches
            ready_rows = df_filtered[df_filtered["Status"] == "Face Ready"].head(12).to_dict(orient="records")
            if player_profiles and ready_rows:
                st.markdown("#### Reference Portrait Preview (Face Ready Players)")
                g_cols = st.columns(4)
                for idx, r in enumerate(ready_rows):
                    prof = player_profiles.get(r["player_key"], {})
                    lp = prof.get("local_image_path", "")
                    if lp and Path(lp).exists():
                        with g_cols[idx % 4]:
                            st.image(lp, caption=f"{r['display_name']} ({prof.get('position') or 'Player'})", use_container_width=True)
        else:
            meta_c1, meta_c2, meta_c3, meta_c4 = st.columns(4)
            meta_c1.metric("Total Players", db.num_players)
            meta_c2.metric("Total Embeddings", db.num_embeddings)
            meta_c3.metric("Model", db.model_name)
            meta_c4.metric("Vector Dim", db.embedding_dim)
            df_players = db.to_dataframe().sort_values("display_name")
            search_q = st.text_input("Search player by name", placeholder="Search ...")
            df_filtered = df_players[
                df_players["display_name"].str.contains(search_q.strip(), case=False, na=False)
            ] if search_q.strip() else df_players
            st.dataframe(df_filtered, hide_index=True, use_container_width=True)

        if db is not None and db.num_players > 0:
            with st.expander("Remove a Player from Face Recognition Database"):
                to_remove = st.selectbox("Select player to remove", options=sorted(db.display_names.values()))
                if st.button("🗑️ Remove Selected Player", type="secondary"):
                    removed = db.remove_player(to_remove)
                    db.save()
                    st.success(f"Removed {removed} embedding(s) for **{to_remove}**. Refreshing ...")
                    st.rerun()


# ---------------------------------------------------------------------------
# TAB 4: EVALUATION REPORT (REAL METRICS ONLY)
# ---------------------------------------------------------------------------
with tab_eval:
    st.subheader("Model Evaluation & Threshold Calibration")
    if not DEFAULT_EVAL_REPORT_PATH.exists():
        st.info(
            "No evaluation report has been generated yet.\n\n"
            "To compute real, leakage-free metrics on your dataset, run:\n"
            "```bash\n"
            "python scripts/02_preprocess_and_split.py\n"
            "python scripts/03_build_database.py\n"
            "python scripts/04_evaluate.py\n"
            "```"
        )
    else:
        report = load_json(DEFAULT_EVAL_REPORT_PATH)
        st.caption(
            f"Model: `{report.get('model_name')}` | Detector: `{report.get('detector_backend')}` | "
            f"Strategy: `{report.get('strategy')}` | Players: `{report.get('registered_players')}`"
        )

        if report.get("calibration_warning"):
            st.warning(report["calibration_warning"])

        closed = report.get("closed_set_test_metrics", {})
        opened = report.get("open_set_test_metrics", {})
        cal = report.get("calibration", {})

        st.markdown("#### Closed-Set Identification (Known Players Test Split)")
        if closed:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Accuracy", f"{closed.get('accuracy', 0):.3f}")
            m2.metric("Precision (Macro)", f"{closed.get('precision_macro', 0):.3f}")
            m3.metric("Recall (Macro)", f"{closed.get('recall_macro', 0):.3f}")
            m4.metric("F1 (Macro)", f"{closed.get('f1_macro', 0):.3f}")
            m5.metric("Samples", closed.get("num_samples", 0))

        st.markdown("#### Open-Set Recognition (Known + Unknown Holdout Test Split)")
        o1, o2, o3, o4, o5 = st.columns(5)
        o1.metric("Accuracy", f"{opened.get('accuracy', 0):.3f}")
        o2.metric("F1 (Macro)", f"{opened.get('f1_macro', 0):.3f}")
        o3.metric("Threshold", f"{cal.get('cosine_threshold', 0):.3f}")
        o4.metric("Test FAR (Unknown Accepted)", f"{opened.get('test_far_unknown_accepted', 'N/A')}")
        o5.metric("Test FRR (Known Rejected)", f"{opened.get('test_frr_known_rejected', 'N/A')}")

        st.divider()
        p_col1, p_col2 = st.columns(2)
        if DEFAULT_THRESHOLD_CURVE_PATH.exists():
            with p_col1:
                st.image(str(DEFAULT_THRESHOLD_CURVE_PATH), caption="Threshold Calibration (Val Split)", use_container_width=True)
        if DEFAULT_SIM_DIST_PATH.exists():
            with p_col2:
                st.image(str(DEFAULT_SIM_DIST_PATH), caption="Similarity Distributions (Test Split)", use_container_width=True)

        if DEFAULT_CONFUSION_MATRIX_PATH.exists():
            st.image(str(DEFAULT_CONFUSION_MATRIX_PATH), caption="Open-Set Confusion Matrix (Test Split)", use_container_width=True)

        with st.expander("View Raw Per-Class Report (JSON)"):
            st.json(report.get("per_class_report", {}))


# ---------------------------------------------------------------------------
# TAB 5: BEGINNER-FRIENDLY GUIDE
# ---------------------------------------------------------------------------
with tab_guide:
    st.subheader("Complete End-to-End Workflow")
    st.markdown(
        """
        1. **Collect Dataset** (Kaggle, Wikimedia Commons, or any ZIP/folder):
           ```bash
           python scripts/01_collect_dataset.py --list-kaggle
           python scripts/01_collect_dataset.py --kaggle-all
           python scripts/01_collect_dataset.py --wikimedia --max-players 100 --max-images 10
           ```
        2. **Preprocess & Split Without Data Leakage** (deduplicates exact + near-duplicate photos & holds out unknown players):
           ```bash
           python scripts/02_preprocess_and_split.py --min-images 5
           ```
        3. **Extract Embeddings & Build Dynamic Face Database**:
           ```bash
           python scripts/03_build_database.py --model ArcFace --detector retinaface
           ```
        4. **Evaluate & Calibrate Unknown-Person Threshold**:
           ```bash
           python scripts/04_evaluate.py --strategy hybrid
           ```
        5. **Run the Web App**:
           ```bash
           streamlit run app.py
           ```
        """
    )
    st.info(
        "Tip: Always respect dataset licenses and attribution rules. The Wikimedia collector logs "
        "every image license and source URL automatically inside `data/licenses/wikimedia_manifest.csv`."
    )

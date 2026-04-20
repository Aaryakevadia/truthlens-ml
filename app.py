import os
import cv2
import sys
import tempfile
import numpy as np
import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import streamlit as st
import tensorflow as tf
from facenet_pytorch import MTCNN
import torch
from moviepy import VideoFileClip

# ===========================
#  PAGE CONFIGURATION
# ===========================
st.set_page_config(
    page_title="TruthLens | Deepfake Detector",
    page_icon="🔍",
    layout="wide"
)

# ===========================
#  CUSTOM CSS STYLING
# ===========================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #0d0d0d;
        color: #e0e0e0;
    }

    .stApp {
        background: linear-gradient(135deg, #0d0d0d 0%, #111827 100%);
    }

    .hero-header {
        text-align: center;
        padding: 3rem 0 2rem 0;
    }

    .hero-title {
        font-size: 3.5rem;
        font-weight: 900;
        background: linear-gradient(90deg, #60a5fa, #a78bfa, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }

    .hero-subtitle {
        font-size: 1.1rem;
        color: #9ca3af;
        font-weight: 300;
        margin-bottom: 0;
    }

    .badge {
        display: inline-block;
        background: rgba(96, 165, 250, 0.1);
        border: 1px solid rgba(96, 165, 250, 0.3);
        color: #60a5fa;
        padding: 0.3rem 0.9rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 1.5rem;
    }

    .upload-zone {
        background: rgba(255, 255, 255, 0.03);
        border: 2px dashed rgba(96, 165, 250, 0.3);
        border-radius: 16px;
        padding: 2rem;
        margin: 1rem 0;
        transition: all 0.3s ease;
    }

    .info-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin: 0.5rem 0;
    }

    .metric-label {
        font-size: 0.75rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
    }

    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #f9fafb;
    }

    .verdict-fake {
        background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(220,38,38,0.05));
        border: 2px solid rgba(239, 68, 68, 0.5);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        text-align: center;
        animation: pulse-red 2s infinite;
    }

    .verdict-real {
        background: linear-gradient(135deg, rgba(16,185,129,0.15), rgba(5,150,105,0.05));
        border: 2px solid rgba(16, 185, 129, 0.5);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        text-align: center;
        animation: pulse-green 2s infinite;
    }

    .verdict-title-fake {
        font-size: 2.5rem;
        font-weight: 900;
        color: #ef4444;
    }

    .verdict-title-real {
        font-size: 2.5rem;
        font-weight: 900;
        color: #10b981;
    }

    .verdict-desc {
        font-size: 1rem;
        color: #9ca3af;
        margin-top: 0.5rem;
    }

    .confidence-bar-wrapper {
        background: rgba(255,255,255,0.05);
        border-radius: 999px;
        height: 10px;
        margin: 1rem 0;
        overflow: hidden;
    }

    .architecture-box {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(96, 165, 250, 0.2);
        border-radius: 12px;
        padding: 1.5rem;
        font-family: 'Courier New', monospace;
        font-size: 0.72rem;
        line-height: 1.6;
        color: #94a3b8;
        white-space: pre;
        overflow-x: auto;
    }

    @keyframes pulse-red {
        0%, 100% { box-shadow: 0 0 0 0 rgba(239,68,68,0.0); }
        50% { box-shadow: 0 0 20px 4px rgba(239,68,68,0.2); }
    }
    @keyframes pulse-green {
        0%, 100% { box-shadow: 0 0 0 0 rgba(16,185,129,0.0); }
        50% { box-shadow: 0 0 20px 4px rgba(16,185,129,0.2); }
    }

    div[data-testid="stFileUploader"] {
        background: rgba(255,255,255,0.02);
        border: 2px dashed rgba(96, 165, 250, 0.25);
        border-radius: 14px;
        padding: 1rem;
    }

    div[data-testid="stButton"] > button {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        width: 100%;
        transition: all 0.3s;
    }
    div[data-testid="stButton"] > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(59,130,246,0.4);
    }
</style>
""", unsafe_allow_html=True)

SIZE = 224
MODEL_PATH = "models/truthlens_custom_best.keras"

# ===========================
#  MODEL CACHING
# ===========================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

@st.cache_resource
def load_mtcnn():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return MTCNN(keep_all=False, select_largest=True, post_process=False, device=device)

# ===========================
#  FEATURE EXTRACTION
# ===========================
def extract_single_chunk(video_path, mtcnn, target_time_sec, total_duration):
    """Extracts one face + spectrogram pair from a specific timestamp."""
    face_img = None
    face_display = None
    spec_img = None
    spec_display = None
    sr_target = 16000

    # --- VISUAL ---
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        fps = cap.get(cv2.CAP_PROP_FPS)
        target_frame = int(target_time_sec * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, target_frame - 15))
        for _ in range(30):
            ret, frame = cap.read()
            if not ret: break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes, _ = mtcnn.detect(frame_rgb)
            if boxes is not None:
                box = boxes[0]
                x1, y1, x2, y2 = [int(b) for b in box]
                h, w = frame.shape[:2]
                face_crop = frame_rgb[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
                if face_crop.size > 0:
                    face_display = cv2.resize(face_crop, (SIZE, SIZE))
                    face_img = face_display / 255.0
                    break
    cap.release()

    # --- AUDIO ---
    temp_audio = os.path.join(tempfile.gettempdir(), f"tl_chunk_{int(target_time_sec*100)}.wav")
    try:
        clip = VideoFileClip(video_path)
        if clip.audio is not None:
            clip.audio.write_audiofile(temp_audio, logger=None)
            clip.audio.close()
        clip.close()

        if os.path.exists(temp_audio):
            y_full, sr = librosa.load(temp_audio, sr=sr_target)
            start_sample = int(target_time_sec * sr)
            end_sample = start_sample + int(3.0 * sr)
            y_chunk = y_full[start_sample:end_sample]
            if len(y_chunk) < sr * 3:
                y_chunk = np.pad(y_chunk, (0, max(0, sr * 3 - len(y_chunk))))

            S = librosa.feature.melspectrogram(y=y_chunk, sr=sr, n_mels=128)
            S_dB = librosa.power_to_db(S, ref=np.max)
            fig, ax = plt.subplots(figsize=(3.11, 3.11), dpi=72)
            ax.imshow(S_dB, aspect='auto', origin='lower')  # Must match build_dataset.py colormap (default viridis)
            ax.axis('off')
            plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
            plt.margins(0, 0)
            fig.canvas.draw()
            spec_crop = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
            spec_crop = spec_crop.reshape(fig.canvas.get_width_height()[::-1] + (4,))
            spec_display = spec_crop[:, :, :3]
            plt.close(fig)
            spec_resized = cv2.resize(spec_display, (SIZE, SIZE))
            spec_img = spec_resized / 255.0
            try: os.remove(temp_audio)
            except: pass
    except Exception:
        pass

    return face_img, spec_img, face_display, spec_display

# ===========================
#  MAIN UI
# ===========================
st.markdown("""
<div class="hero-header">
    <div class="badge">🔍 AI-Powered Authenticity Verification</div>
    <div class="hero-title">TruthLens</div>
    <div class="hero-subtitle">Multimodal Deepfake Detection via Symmetric Cross-Attention Neural Architecture</div>
</div>
""", unsafe_allow_html=True)

st.divider()

# ---- Two Column Layout ----
left_col, right_col = st.columns([1.2, 1], gap="large")

with left_col:
    st.markdown("### 📤 Upload a Video")
    st.markdown('<p style="color:#6b7280; font-size:0.85rem;">Upload any .mp4 or .mov video file to analyze. The AI will examine both the visual and audio stream simultaneously.</p>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        label="Drop your video here",
        type=["mp4", "mov", "avi"],
        label_visibility="collapsed"
    )

    if uploaded_file:
        st.video(uploaded_file)

    analyze_btn = st.button("🚀 Analyze for Deepfake", disabled=(uploaded_file is None))

with right_col:
    st.markdown("### 🧠 How It Works")
    st.markdown("""
    <div class="info-card">
        <div class="metric-label">Architecture</div>
        <div style="color:#60a5fa; font-weight:600;">DS-SE Blocks + Symmetric Cross-Attention</div>
    </div>
    <div class="info-card">
        <div class="metric-label">Visual Stream</div>
        <div style="color:#e0e0e0; font-size:0.9rem;">MTCNN face detection → 5-layer Depthwise-Separable CNN → 512-dim token patches</div>
    </div>
    <div class="info-card">
        <div class="metric-label">Audio Stream</div>
        <div style="color:#e0e0e0; font-size:0.9rem;">Mel-Spectrogram (128 bands, 3 secs) → 5-layer DS-SE CNN → 512-dim token patches</div>
    </div>
    <div class="info-card">
        <div class="metric-label">Fusion Layer</div>
        <div style="color:#e0e0e0; font-size:0.9rem;">Video tokens attend Audio (4 heads) while Audio tokens attend Video (4 heads) simultaneously</div>
    </div>
    <div class="info-card">
        <div class="metric-label">Training Dataset</div>
        <div style="color:#e0e0e0; font-size:0.9rem;">FakeAVCeleb v1.2 — 8,000+ segments via Dense Multi-Frame Extraction</div>
    </div>
    """, unsafe_allow_html=True)

# ===========================
#  RUN INFERENCE
# ===========================
if analyze_btn and uploaded_file:
    st.divider()

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    status_box = st.empty()
    
    try:
        model = load_model()
        mtcnn = load_mtcnn()

        # Get video duration
        cap_probe = cv2.VideoCapture(tmp_path)
        fps_probe = cap_probe.get(cv2.CAP_PROP_FPS)
        total_frames_probe = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT))
        cap_probe.release()
        duration = total_frames_probe / max(fps_probe, 1)

        NUM_CHUNKS = 5
        spacing = duration / max(1, NUM_CHUNKS)
        timestamps = [min((i * spacing) + spacing / 2.0, duration - 0.5) for i in range(NUM_CHUNKS)]

        all_preds = []
        best_face_display = None
        best_spec_display = None

        for idx, t in enumerate(timestamps):
            status_box.info(f"🔬 Analyzing temporal chunk {idx+1}/{NUM_CHUNKS} (t={t:.1f}s)...")
            f_img, s_img, f_disp, s_disp = extract_single_chunk(tmp_path, mtcnn, t, duration)
            if f_img is not None and s_img is not None:
                face_batch = np.expand_dims(f_img, axis=0)
                spec_batch = np.expand_dims(s_img, axis=0)
                pred = model.predict(
                    {"visual_input": face_batch, "audio_input": spec_batch}, verbose=0
                )[0][0]
                all_preds.append(float(pred))
                if best_face_display is None:
                    best_face_display = f_disp
                    best_spec_display = s_disp

        if len(all_preds) == 0:
            status_box.error("❌ Could not extract features from any segment of this video.")
        else:
            prediction = float(np.mean(all_preds))
            status_box.empty()
            
            # ---- Show Extracted Features ----
            st.markdown("### 🔬 What TruthLens Analyzed")
            feat_col1, feat_col2 = st.columns(2)
            with feat_col1:
                if best_face_display is not None:
                    st.image(best_face_display, caption="Sample Extracted Face Region", use_container_width=True)
            with feat_col2:
                if best_spec_display is not None:
                    st.image(best_spec_display, caption="Sample Mel-Spectrogram", use_container_width=True)

            st.caption(f"📊 Ensemble of {len(all_preds)} temporal chunks | Individual scores: {[f'{p:.3f}' for p in all_preds]}")

            st.divider()

            # ---- Always-Visible Score Debug Panel ----
            DECISION_THRESHOLD = 0.28  # Lowered to improve recall on unseen deepfake methods
            st.markdown("### 📊 Raw Prediction Scores (Debug)")
            score_cols = st.columns(len(all_preds) + 1)
            for i, score in enumerate(all_preds):
                color = "🔴" if score > DECISION_THRESHOLD else "🟢"
                score_cols[i].metric(f"{color} Chunk {i+1}", f"{score:.4f}")
            score_cols[-1].metric("🎯 Avg Score", f"{prediction:.4f}")
            st.caption(f"Threshold: {DECISION_THRESHOLD} | Scores above threshold → Fake")

            st.divider()

            # ---- Verdict ----
            st.markdown("### 🎯 TruthLens Verdict")
            
            if prediction > DECISION_THRESHOLD:
                confidence = prediction * 100
                st.markdown(f"""
                <div class="verdict-fake">
                    <div class="verdict-title-fake">🚨 DEEPFAKE DETECTED</div>
                    <div class="verdict-desc">The Symmetric Cross-Attention analysis detected audio-visual inconsistencies suggesting AI manipulation.</div>
                    <div style="margin-top:1.5rem;">
                        <div class="metric-label" style="margin-bottom:0.5rem;">Deepfake Confidence</div>
                        <div class="metric-value" style="color:#ef4444;">{confidence:.1f}%</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                confidence = (1.0 - prediction) * 100
                st.markdown(f"""
                <div class="verdict-real">
                    <div class="verdict-title-real">✅ AUTHENTIC MEDIA</div>
                    <div class="verdict-desc">The audio-visual streams appear naturally synchronized. No deepfake artifacts detected by the model.</div>
                    <div style="margin-top:1.5rem;">
                        <div class="metric-label" style="margin-bottom:0.5rem;">Authenticity Confidence</div>
                        <div class="metric-value" style="color:#10b981;">{confidence:.1f}%</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # ---- Raw Score ----
            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander("🔢 View Raw Prediction Details"):
                c1, c2, c3 = st.columns(3)
                c1.metric("Raw Score", f"{prediction:.4f}", help="0 = Real, 1 = Fake")
                c2.metric("Decision Threshold", "0.28")
                c3.metric("Test Set Accuracy", "94%", help="Model accuracy on 3,192 held-out test segments")

    finally:
        try:
            os.unlink(tmp_path)
        except:
            pass

st.divider()
st.markdown('<p style="text-align:center; color:#374151; font-size:0.8rem;">TruthLens v1.0 — Custom DS-SE Multimodal Architecture | FakeAVCeleb v1.2 | Built from scratch</p>', unsafe_allow_html=True)

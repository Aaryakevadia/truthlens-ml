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

SIZE               = 224
MODEL_PATH         = "models/truthlens_v2_best.keras"
DECISION_THRESHOLD = 0.28
NUM_CHUNKS         = 5

st.set_page_config(page_title="TruthLens v2 | Deepfake Detector", page_icon="🔍", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; background-color: #0d0d0d; color: #e0e0e0; }
    .stApp { background: linear-gradient(135deg, #0d0d0d 0%, #111827 100%); }
    .hero-header { text-align: center; padding: 3rem 0 2rem 0; }
    .hero-title {
        font-size: 3.5rem; font-weight: 900;
        background: linear-gradient(90deg, #60a5fa, #a78bfa, #f472b6);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.5rem;
    }
    .hero-subtitle { font-size: 1.1rem; color: #9ca3af; font-weight: 300; }
    .badge {
        display: inline-block; background: rgba(96,165,250,0.1);
        border: 1px solid rgba(96,165,250,0.3); color: #60a5fa;
        padding: 0.3rem 0.9rem; border-radius: 999px;
        font-size: 0.75rem; font-weight: 600; letter-spacing: 0.05em;
        text-transform: uppercase; margin-bottom: 1.5rem;
    }
    .info-card {
        background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px; padding: 1.2rem 1.5rem; margin: 0.5rem 0;
    }
    .metric-label { font-size: 0.75rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600; }
    .metric-value { font-size: 1.8rem; font-weight: 700; color: #f9fafb; }
    .verdict-fake {
        background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(220,38,38,0.05));
        border: 2px solid rgba(239,68,68,0.5); border-radius: 16px;
        padding: 2rem 2.5rem; text-align: center; animation: pulse-red 2s infinite;
    }
    .verdict-real {
        background: linear-gradient(135deg, rgba(16,185,129,0.15), rgba(5,150,105,0.05));
        border: 2px solid rgba(16,185,129,0.5); border-radius: 16px;
        padding: 2rem 2.5rem; text-align: center; animation: pulse-green 2s infinite;
    }
    .verdict-title-fake { font-size: 2.5rem; font-weight: 900; color: #ef4444; }
    .verdict-title-real { font-size: 2.5rem; font-weight: 900; color: #10b981; }
    .verdict-desc { font-size: 1rem; color: #9ca3af; margin-top: 0.5rem; }
    @keyframes pulse-red  { 0%,100% { box-shadow: 0 0 0 0 rgba(239,68,68,0.0); } 50% { box-shadow: 0 0 20px 4px rgba(239,68,68,0.2); } }
    @keyframes pulse-green{ 0%,100% { box-shadow: 0 0 0 0 rgba(16,185,129,0.0);} 50% { box-shadow: 0 0 20px 4px rgba(16,185,129,0.2);} }
    div[data-testid="stFileUploader"] { background: rgba(255,255,255,0.02); border: 2px dashed rgba(96,165,250,0.25); border-radius: 14px; padding: 1rem; }
    div[data-testid="stButton"] > button {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6); color: white;
        border: none; border-radius: 10px; padding: 0.75rem 2rem;
        font-weight: 600; font-size: 1rem; width: 100%; transition: all 0.3s;
    }
    div[data-testid="stButton"] > button:hover { transform: translateY(-2px); box-shadow: 0 8px 25px rgba(59,130,246,0.4); }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


@st.cache_resource
def load_mtcnn():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return MTCNN(keep_all=False, select_largest=True, post_process=False, device=device)


def extract_single_chunk(video_path, mtcnn, target_time_sec):
    """Extract one face + spectrogram pair. Returns (face_input, spec_input, face_display, spec_display)."""
    face_img = face_display = spec_img = spec_display = None
    sr_target = 16000

    # --- Visual ---
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        fps          = cap.get(cv2.CAP_PROP_FPS)
        target_frame = int(target_time_sec * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, target_frame - 15))
        for _ in range(30):
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes, _  = mtcnn.detect(frame_rgb)
            if boxes is not None:
                x1, y1, x2, y2 = [int(b) for b in boxes[0]]
                h, w = frame_rgb.shape[:2]
                crop = frame_rgb[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                if crop.size > 0:
                    face_display = cv2.resize(crop, (SIZE, SIZE))
                    # EfficientNet expects its own preprocessing
                    face_img = tf.keras.applications.efficientnet.preprocess_input(
                        face_display.astype(np.float32)
                    )
                    break
    cap.release()

    # --- Audio ---
    try:
        clip = VideoFileClip(video_path)
        if clip.audio is not None:
            audio_arr = clip.audio.to_soundarray(fps=sr_target)
            clip.audio.close()
        clip.close()

        y_full = audio_arr.mean(axis=1).astype(np.float32) if audio_arr.ndim > 1 else audio_arr.astype(np.float32)
        start   = int(target_time_sec * sr_target)
        y_chunk = y_full[start:start + sr_target * 3]
        if len(y_chunk) < sr_target * 3:
            y_chunk = np.pad(y_chunk, (0, sr_target * 3 - len(y_chunk)))

        S    = librosa.feature.melspectrogram(y=y_chunk, sr=sr_target, n_mels=128)
        S_dB = librosa.power_to_db(S, ref=np.max)

        fig, ax = plt.subplots(figsize=(3.11, 3.11), dpi=72)
        ax.imshow(S_dB, aspect='auto', origin='lower')
        ax.axis('off')
        plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
        plt.margins(0, 0)
        fig.canvas.draw()
        buf          = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        buf          = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        spec_display = buf[:, :, :3]
        plt.close(fig)

        spec_resized = cv2.resize(spec_display, (SIZE, SIZE))
        spec_img     = spec_resized / 255.0
    except Exception:
        pass

    return face_img, spec_img, face_display, spec_display


# ===========================
#  MAIN UI
# ===========================
st.markdown("""
<div class="hero-header">
    <div class="badge">🔍 AI-Powered Authenticity Verification</div>
    <div class="hero-title">TruthLens v2</div>
    <div class="hero-subtitle">EfficientNet-B0 Visual Backbone + DS-SE Audio + Symmetric Cross-Attention</div>
</div>
""", unsafe_allow_html=True)

st.divider()

left_col, right_col = st.columns([1.2, 1], gap="large")

with left_col:
    st.markdown("### 📤 Upload a Video")
    st.markdown('<p style="color:#6b7280; font-size:0.85rem;">Upload any .mp4, .mov, or .avi file. The AI examines both visual and audio streams simultaneously.</p>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Drop your video here", type=["mp4", "mov", "avi"], label_visibility="collapsed")
    if uploaded_file:
        st.video(uploaded_file)
    analyze_btn = st.button("🚀 Analyze for Deepfake", disabled=(uploaded_file is None))

with right_col:
    st.markdown("### 🧠 What's New in v2")
    st.markdown("""
    <div class="info-card">
        <div class="metric-label">Visual Backbone</div>
        <div style="color:#60a5fa; font-weight:600;">EfficientNet-B0 (ImageNet pretrained)</div>
    </div>
    <div class="info-card">
        <div class="metric-label">Audio Backbone</div>
        <div style="color:#e0e0e0; font-size:0.9rem;">DS-SE CNN (5 blocks, trained from scratch)</div>
    </div>
    <div class="info-card">
        <div class="metric-label">Training Strategy</div>
        <div style="color:#e0e0e0; font-size:0.9rem;">Phase 1: frozen backbone (30 epochs) → Phase 2: fine-tune top 50 layers (70 epochs)</div>
    </div>
    <div class="info-card">
        <div class="metric-label">Fusion</div>
        <div style="color:#e0e0e0; font-size:0.9rem;">Symmetric Cross-Attention (4 heads, 128 key-dim)</div>
    </div>
    <div class="info-card">
        <div class="metric-label">Detection Threshold</div>
        <div style="color:#e0e0e0; font-size:0.9rem;">0.28 — tuned for higher recall on unseen deepfake methods</div>
    </div>
    """, unsafe_allow_html=True)

# ===========================
#  RUN INFERENCE
# ===========================
if analyze_btn and uploaded_file:
    st.divider()

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    status_box = st.empty()

    try:
        model = load_model()
        mtcnn = load_mtcnn()

        cap_probe    = cv2.VideoCapture(tmp_path)
        fps_probe    = cap_probe.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT))
        cap_probe.release()
        duration = total_frames / max(fps_probe, 1)

        spacing    = duration / max(1, NUM_CHUNKS)
        timestamps = [min((i * spacing) + spacing / 2.0, duration - 0.5) for i in range(NUM_CHUNKS)]

        all_preds        = []
        best_face_display = None
        best_spec_display = None

        for idx, t in enumerate(timestamps):
            status_box.info(f"🔬 Analyzing chunk {idx+1}/{NUM_CHUNKS} (t={t:.1f}s)...")
            f_img, s_img, f_disp, s_disp = extract_single_chunk(tmp_path, mtcnn, t)
            if f_img is not None and s_img is not None:
                pred = float(model.predict(
                    {"visual_input": np.expand_dims(f_img, 0),
                     "audio_input":  np.expand_dims(s_img, 0)},
                    verbose=0
                )[0][0])
                all_preds.append(pred)
                if best_face_display is None:
                    best_face_display = f_disp
                    best_spec_display = s_disp

        if not all_preds:
            status_box.error("❌ Could not extract features from any segment.")
        else:
            prediction = float(np.mean(all_preds))
            status_box.empty()

            st.markdown("### 🔬 What TruthLens Analyzed")
            c1, c2 = st.columns(2)
            with c1:
                if best_face_display is not None:
                    st.image(best_face_display, caption="Extracted Face", use_container_width=True)
            with c2:
                if best_spec_display is not None:
                    st.image(best_spec_display, caption="Mel-Spectrogram", use_container_width=True)

            st.caption(f"📊 {len(all_preds)} temporal chunks | Scores: {[f'{p:.3f}' for p in all_preds]}")
            st.divider()

            st.markdown("### 📊 Raw Scores (Debug)")
            score_cols = st.columns(len(all_preds) + 1)
            for i, s in enumerate(all_preds):
                score_cols[i].metric(f"{'🔴' if s > DECISION_THRESHOLD else '🟢'} Chunk {i+1}", f"{s:.4f}")
            score_cols[-1].metric("🎯 Avg", f"{prediction:.4f}")
            st.caption(f"Threshold: {DECISION_THRESHOLD}")

            st.divider()
            st.markdown("### 🎯 TruthLens v2 Verdict")

            if prediction > DECISION_THRESHOLD:
                confidence = prediction * 100
                st.markdown(f"""
                <div class="verdict-fake">
                    <div class="verdict-title-fake">🚨 DEEPFAKE DETECTED</div>
                    <div class="verdict-desc">Cross-attention analysis detected audio-visual inconsistencies.</div>
                    <div style="margin-top:1.5rem;">
                        <div class="metric-label">Deepfake Confidence</div>
                        <div class="metric-value" style="color:#ef4444;">{confidence:.1f}%</div>
                    </div>
                </div>""", unsafe_allow_html=True)
            else:
                confidence = (1.0 - prediction) * 100
                st.markdown(f"""
                <div class="verdict-real">
                    <div class="verdict-title-real">✅ AUTHENTIC MEDIA</div>
                    <div class="verdict-desc">Audio-visual streams appear naturally synchronized.</div>
                    <div style="margin-top:1.5rem;">
                        <div class="metric-label">Authenticity Confidence</div>
                        <div class="metric-value" style="color:#10b981;">{confidence:.1f}%</div>
                    </div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander("🔢 Raw Prediction Details"):
                c1, c2, c3 = st.columns(3)
                c1.metric("Raw Score", f"{prediction:.4f}", help="0=Real, 1=Fake")
                c2.metric("Threshold", f"{DECISION_THRESHOLD}")
                c3.metric("Model", "TruthLens v2")

    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

st.divider()
st.markdown('<p style="text-align:center; color:#374151; font-size:0.8rem;">TruthLens v2 — EfficientNet-B0 + DS-SE Audio + Symmetric Cross-Attention | FakeAVCeleb v1.2</p>', unsafe_allow_html=True)

import os
import sys
import cv2
import numpy as np
import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
import torch
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from facenet_pytorch import MTCNN
from moviepy import VideoFileClip

SIZE             = 224
MODEL_PATH       = "models/truthlens_v2_best.keras"
DECISION_THRESHOLD = 0.28


def extract_features(video_path, mtcnn):
    """Extract one face crop + one mel-spectrogram from the video midpoint."""
    face_img = None
    spec_img = None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None

    fps          = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration     = total_frames / max(fps, 1)
    target_time  = duration / 2.0
    target_frame = int(target_time * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, target_frame - 15))
    for _ in range(30):
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes, _ = mtcnn.detect(frame_rgb)
        if boxes is not None:
            x1, y1, x2, y2 = [int(b) for b in boxes[0]]
            h, w = frame_rgb.shape[:2]
            crop = frame_rgb[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            if crop.size > 0:
                resized = cv2.resize(crop, (SIZE, SIZE)).astype(np.float32)
                # EfficientNet preprocessing
                face_img = tf.keras.applications.efficientnet.preprocess_input(resized)
                break
    cap.release()

    # Audio
    try:
        clip = VideoFileClip(video_path)
        if clip.audio is not None:
            audio_arr = clip.audio.to_soundarray(fps=16000)
            clip.audio.close()
        clip.close()

        sr = 16000
        y = audio_arr.mean(axis=1).astype(np.float32) if audio_arr.ndim > 1 else audio_arr.astype(np.float32)
        start = int(target_time * sr)
        y_chunk = y[start:start + sr * 3]
        if len(y_chunk) < sr * 3:
            y_chunk = np.pad(y_chunk, (0, sr * 3 - len(y_chunk)))

        S    = librosa.feature.melspectrogram(y=y_chunk, sr=sr, n_mels=128)
        S_dB = librosa.power_to_db(S, ref=np.max)

        fig, ax = plt.subplots(figsize=(3.11, 3.11), dpi=72)
        ax.imshow(S_dB, aspect='auto', origin='lower')
        ax.axis('off')
        plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
        plt.margins(0, 0)
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        plt.close(fig)

        spec_img = cv2.resize(buf[:, :, :3], (SIZE, SIZE)) / 255.0
    except Exception as e:
        print(f"Audio extraction failed: {e}")

    return face_img, spec_img


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_v2.py <path/to/video.mp4>")
        sys.exit(1)

    video_path = sys.argv[1]
    if not os.path.exists(video_path):
        print(f"File not found: {video_path}")
        sys.exit(1)

    print(f"Loading model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mtcnn  = MTCNN(keep_all=False, select_largest=True, post_process=False, device=device)

    print(f"Extracting features from: {video_path}")
    face_img, spec_img = extract_features(video_path, mtcnn)

    if face_img is None or spec_img is None:
        print("Could not extract face or spectrogram from video.")
        sys.exit(1)

    face_batch = np.expand_dims(face_img, axis=0)
    spec_batch = np.expand_dims(spec_img, axis=0)

    score = float(model.predict({"visual_input": face_batch, "audio_input": spec_batch}, verbose=0)[0][0])

    label      = "DEEPFAKE" if score > DECISION_THRESHOLD else "REAL"
    confidence = score * 100 if score > DECISION_THRESHOLD else (1 - score) * 100

    print(f"\n{'='*40}")
    print(f"  Result     : {label}")
    print(f"  Raw Score  : {score:.4f}  (threshold: {DECISION_THRESHOLD})")
    print(f"  Confidence : {confidence:.1f}%")
    print(f"{'='*40}")


if __name__ == "__main__":
    main()

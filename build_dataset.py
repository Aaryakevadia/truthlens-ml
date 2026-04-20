import os
import cv2
import json
import numpy as np
import librosa
import random
import warnings
import torch
import multiprocessing
from tqdm import tqdm
from facenet_pytorch import MTCNN
from moviepy import VideoFileClip
from PIL import Image
from matplotlib import cm

warnings.filterwarnings("ignore")

# =================CONFIGURATION=================
DATASET_ROOT = "FakeAVCeleb_v1.2"
OUTPUT_DIR_FACES = "data/faces"
OUTPUT_DIR_SPECS = "data/spectrograms"
METADATA_OUT_PATH = "data/metadata.json"

TARGET_REAL_SEGMENTS  = 8000
TARGET_FAKE_FAKEAUDIO = 2667  # FakeVideo + FakeAudio (Wav2Lip full replacement)
TARGET_FAKE_REALAUDIO = 2667  # FakeVideo + RealAudio (face-swap only)
TARGET_REAL_FAKEAUDIO = 2666  # RealVideo + FakeAudio (voice-clone only)
NUM_CHUNKS_PER_VIDEO  = 16
NUM_WORKERS = 4  # Tune to CPU core count
# ===============================================

SIZE = 224

# Per-worker MTCNN — initialized once per process via Pool initializer
_mtcnn = None


def init_worker():
    global _mtcnn
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _mtcnn = MTCNN(keep_all=False, select_largest=True, post_process=False, device=device)


def save_spectrogram(S_dB, path):
    """Save mel-spectrogram as viridis PNG without matplotlib figure overhead."""
    norm = (S_dB - S_dB.min()) / (S_dB.max() - S_dB.min() + 1e-8)
    rgb = (cm.viridis(norm)[:, :, :3] * 255).astype(np.uint8)
    rgb = rgb[::-1]  # origin='lower' convention — flip vertical axis
    Image.fromarray(rgb).resize((SIZE, SIZE), Image.LANCZOS).save(path)


def extract_dense_segments(args):
    """
    Process one video and return {part_id: label} for newly extracted segments.
    Runs in a worker process with its own MTCNN instance.
    """
    video_path, video_id, is_fake = args
    result = {}

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return result

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total_frames <= 0:
            cap.release()
            return result

        video_duration = total_frames / fps

        # Load audio in-memory — no temp file write/read round-trip
        clip = VideoFileClip(video_path)
        if clip.audio is None:
            clip.close()
            cap.release()
            return result

        audio_arr = clip.audio.to_soundarray(fps=16000)
        clip.audio.close()
        clip.close()

        sr = 16000
        y = audio_arr.mean(axis=1).astype(np.float32) if audio_arr.ndim > 1 else audio_arr.astype(np.float32)

        spacing = video_duration / max(1, NUM_CHUNKS_PER_VIDEO)

        for i in range(NUM_CHUNKS_PER_VIDEO):
            part_id = f"{video_id}_part{i}"

            out_spec = os.path.join(OUTPUT_DIR_SPECS, f"{part_id}.png")
            out_face = os.path.join(OUTPUT_DIR_FACES, f"{part_id}.jpg")
            if os.path.exists(out_spec) and os.path.exists(out_face):
                continue  # Already extracted in a prior run

            target_time_sec = min((i * spacing) + (spacing / 2.0), video_duration - 0.5)
            target_frame = int(target_time_sec * fps)

            # --- Audio chunk ---
            start_sample = int(target_time_sec * sr)
            y_chunk = y[start_sample : start_sample + sr * 3]
            if len(y_chunk) < sr * 3:
                y_chunk = np.pad(y_chunk, (0, sr * 3 - len(y_chunk)))

            # --- Visual: collect 30 candidate frames, then batch-detect faces ---
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, target_frame - 15))
            frames_rgb = []
            for _ in range(30):
                ret, frame = cap.read()
                if not ret:
                    break
                frames_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if not frames_rgb:
                continue

            # One MTCNN call for all 30 frames instead of 30 individual calls
            all_boxes, _ = _mtcnn.detect(frames_rgb)

            face_bgr = None
            for frame_rgb, boxes in zip(frames_rgb, all_boxes):
                if boxes is None:
                    continue
                x1, y1, x2, y2 = [int(b) for b in boxes[0]]
                h, w = frame_rgb.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                face_crop = frame_rgb[y1:y2, x1:x2]
                if face_crop.size > 0:
                    face_resized = cv2.resize(face_crop, (SIZE, SIZE))
                    face_bgr = cv2.cvtColor(face_resized, cv2.COLOR_RGB2BGR)
                    break

            if face_bgr is None:
                continue

            # --- Spectrogram via PIL (no matplotlib figure) ---
            S = librosa.feature.melspectrogram(y=y_chunk, sr=sr, n_mels=128)
            S_dB = librosa.power_to_db(S, ref=np.max)
            save_spectrogram(S_dB, out_spec)
            cv2.imwrite(out_face, face_bgr)

            result[part_id] = is_fake

    except Exception as e:
        print(f"[{video_id}] dropped: {e}")
    finally:
        if 'cap' in locals() and cap is not None:
            cap.release()

    return result


def get_fake_subtype(rel_path):
    if "fakevideo" in rel_path and "fakeaudio" in rel_path:
        return "fake_fakeaudio"
    elif "fakevideo" in rel_path and "realaudio" in rel_path:
        return "fake_realaudio"
    elif "realvideo" in rel_path and "fakeaudio" in rel_path:
        return "real_fakeaudio"
    elif "fake" in rel_path or "wavtolip" in rel_path:
        return "fake_fakeaudio"
    return None


def main():
    os.makedirs(OUTPUT_DIR_FACES, exist_ok=True)
    os.makedirs(OUTPUT_DIR_SPECS, exist_ok=True)
    os.makedirs(os.path.dirname(METADATA_OUT_PATH), exist_ok=True)

    metadata = {}
    if os.path.exists(METADATA_OUT_PATH):
        try:
            with open(METADATA_OUT_PATH, 'r') as f:
                metadata = json.load(f)
        except Exception:
            metadata = {}

    all_video_paths = []
    for root, _, files in os.walk(DATASET_ROOT):
        for file in files:
            if file.endswith(".mp4"):
                all_video_paths.append(os.path.join(root, file))

    random.seed(42)
    random.shuffle(all_video_paths)

    real_done    = sum(1 for v in metadata.values() if v == 0)
    fake_fa_done = 0
    fake_ra_done = 0
    real_fa_done = 0

    print(f"Starting | Current Real={real_done}")
    print(f"Targets: Real={TARGET_REAL_SEGMENTS} | FF={TARGET_FAKE_FAKEAUDIO} | FR={TARGET_FAKE_REALAUDIO} | RF={TARGET_REAL_FAKEAUDIO}")

    # Pre-filter videos to process, estimating contribution per subtype
    tasks = []
    est_real = real_done
    est_ff = est_fr = est_rf = 0

    for video_path in all_video_paths:
        all_fake_done = (est_ff >= TARGET_FAKE_FAKEAUDIO and
                         est_fr >= TARGET_FAKE_REALAUDIO and
                         est_rf >= TARGET_REAL_FAKEAUDIO)
        if est_real >= TARGET_REAL_SEGMENTS and all_fake_done:
            break

        rel_path = os.path.relpath(video_path, DATASET_ROOT).lower().replace("\\", "/")
        subtype = get_fake_subtype(rel_path)
        is_real = (subtype is None)
        is_fake = 0 if is_real else 1

        if is_real and est_real >= TARGET_REAL_SEGMENTS:
            continue
        elif subtype == "fake_fakeaudio" and est_ff >= TARGET_FAKE_FAKEAUDIO:
            continue
        elif subtype == "fake_realaudio" and est_fr >= TARGET_FAKE_REALAUDIO:
            continue
        elif subtype == "real_fakeaudio" and est_rf >= TARGET_REAL_FAKEAUDIO:
            continue

        vid_id = (f"{os.path.basename(os.path.dirname(video_path))}_"
                  f"{os.path.basename(video_path).split('.')[0]}")
        tasks.append((video_path, vid_id, is_fake, subtype, is_real))

        if is_real:
            est_real = min(est_real + NUM_CHUNKS_PER_VIDEO, TARGET_REAL_SEGMENTS)
        elif subtype == "fake_fakeaudio":
            est_ff = min(est_ff + NUM_CHUNKS_PER_VIDEO, TARGET_FAKE_FAKEAUDIO)
        elif subtype == "fake_realaudio":
            est_fr = min(est_fr + NUM_CHUNKS_PER_VIDEO, TARGET_FAKE_REALAUDIO)
        elif subtype == "real_fakeaudio":
            est_rf = min(est_rf + NUM_CHUNKS_PER_VIDEO, TARGET_REAL_FAKEAUDIO)

    # Pool args strip subtype/is_real (worker doesn't need them)
    pool_args = [(t[0], t[1], t[2]) for t in tasks]
    subtypes  = [(t[3], t[4]) for t in tasks]

    print(f"Processing {len(tasks)} videos across {NUM_WORKERS} workers...")

    with multiprocessing.Pool(processes=NUM_WORKERS, initializer=init_worker) as pool:
        for i, new_segments in enumerate(
            tqdm(pool.imap(extract_dense_segments, pool_args), total=len(pool_args))
        ):
            subtype, is_real = subtypes[i]
            count = len(new_segments)

            metadata.update(new_segments)

            if is_real:
                real_done += count
            elif subtype == "fake_fakeaudio":
                fake_fa_done += count
            elif subtype == "fake_realaudio":
                fake_ra_done += count
            elif subtype == "real_fakeaudio":
                real_fa_done += count

            if (i + 1) % 10 == 0:
                with open(METADATA_OUT_PATH, 'w') as f:
                    json.dump(metadata, f, indent=2)

    with open(METADATA_OUT_PATH, 'w') as f:
        json.dump(metadata, f, indent=2)

    total_fake = fake_fa_done + fake_ra_done + real_fa_done
    print(f"\n====================================")
    print(f"Extraction Complete!")
    print(f"Real:              {real_done}")
    print(f"Fake (FakeAudio):  {fake_fa_done}")
    print(f"Fake (RealAudio):  {fake_ra_done}")
    print(f"Fake (VoiceClone): {real_fa_done}")
    print(f"Total Fake:        {total_fake}")
    print(f"====================================")


if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    main()

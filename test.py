import os
import cv2
import sys
import numpy as np
import librosa
import matplotlib
matplotlib.use('Agg') # Force backend to allow headless image buffer extraction
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from facenet_pytorch import MTCNN
import torch
from moviepy.editor import VideoFileClip

SIZE = 224
MODEL_PATH = "D:/DL_Project_KASP/models/truthlens_custom_best.keras"

def extract_features(video_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mtcnn = MTCNN(keep_all=False, select_largest=True, post_process=False, device=device)
    
    # 1. EXTRACT FACE
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): 
        print("Could not open video.")
        return None, None
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = max(0, total_frames // 2 - 15)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    face_img = None
    
    for i in range(30): 
        ret, frame = cap.read()
        if not ret: break
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes, _ = mtcnn.detect(frame_rgb)
        
        if boxes is not None:
            box = boxes[0]
            x1, y1, x2, y2 = [int(b) for b in box]
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            face_crop = frame_rgb[y1:y2, x1:x2]
            if face_crop.size > 0:
                face_resized = cv2.resize(face_crop, (SIZE, SIZE))
                face_img = face_resized / 255.0
                break
    cap.release()
    
    # 2. EXTRACT AUDIO SPECTROGRAM
    temp_audio = "inference_temp.wav"
    spec_img = None
    try:
        clip = VideoFileClip(video_path)
        if clip.audio is not None:
            clip.audio.write_audiofile(temp_audio, logger=None)
            clip.audio.close()
        clip.close()
        
        if os.path.exists(temp_audio):
            y, sr = librosa.load(temp_audio, sr=16000, duration=3.0)
            if len(y) < 16000 * 3:
                y = np.pad(y, (0, 16000 * 3 - len(y)))
                
            S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
            S_dB = librosa.power_to_db(S, ref=np.max)
            
            fig, ax = plt.subplots(figsize=(3.11, 3.11), dpi=72)
            ax.imshow(S_dB, aspect='auto', origin='lower')
            ax.axis('off')
            plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
            plt.margins(0, 0)
            
            # Dump to numpy directly in memory
            fig.canvas.draw()
            spec_crop = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
            spec_crop = spec_crop.reshape(fig.canvas.get_width_height()[::-1] + (4,))
            spec_crop = spec_crop[:, :, :3] # Drop Alpha channel
            plt.close(fig)
            
            spec_resized = cv2.resize(spec_crop, (SIZE, SIZE))
            spec_img = spec_resized / 255.0
            
            import time
            try:
                os.remove(temp_audio)
            except PermissionError:
                time.sleep(0.1)
                try: 
                    os.remove(temp_audio)
                except: 
                    pass
    except Exception as e:
        print(f"Audio extraction failed: {e}")
        pass
        
    return face_img, spec_img

def main():
    if len(sys.argv) < 2:
        print("====================================")
        print("Usage: python src/test.py <path_to_video.mp4>")
        print("Example: python src/test.py my_video.mp4")
        print("====================================")
        return
        
    video_path = sys.argv[1]
    if not os.path.exists(video_path):
        print(f"Error: Could not find file {video_path}")
        return
        
    print("\n[1/3] Loading TruthLens Custom Architecture...")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    
    print(f"[2/3] Extracting Multimodal Features from '{os.path.basename(video_path)}'...")
    face_img, spec_img = extract_features(video_path)
    
    if face_img is None or spec_img is None:
        print("Error: Could not extract both face and audio from this video.")
        return
        
    print("[3/3] Running AI Inference...")
    
    # Add batch dimensionality representing 1 sample
    face_batch = np.expand_dims(face_img, axis=0)
    spec_batch = np.expand_dims(spec_img, axis=0)
    
    prediction = model.predict({"visual_input": face_batch, "audio_input": spec_batch}, verbose=0)[0][0]
    
    print("\n===============================")
    print("      TRUTHLENS VERDICT        ")
    print("===============================\n")
    if prediction > 0.50:
        print(f"🚨 CLASSIFICATION: DEEPFAKE")
        print(f"🚨 CONFIDENCE: {prediction * 100:.2f}%\n")
    else:
        print(f"✅ CLASSIFICATION: REAL")
        print(f"✅ CONFIDENCE: {(1.0 - prediction) * 100:.2f}%\n")

if __name__ == "__main__":
    main()

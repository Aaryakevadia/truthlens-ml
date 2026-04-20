# TruthLens: Multimodal Deepfake Detection System
### Complete Technical Documentation — v3.0 (Final)

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Dataset Pipeline](#2-dataset-pipeline)
3. [Model Architecture](#3-model-architecture)
4. [Training Strategy](#4-training-strategy)
5. [Inference Pipeline](#5-inference-pipeline)
6. [Web Interface](#6-web-interface)
7. [Results & Benchmarks](#7-results--benchmarks)
8. [Architecture Diagram](#8-architecture-diagram)
9. [Project Evolution Timeline](#9-project-evolution-timeline)

---

## 1. Project Overview

**TruthLens** is a multimodal deepfake detection system built entirely from scratch — no pre-trained neural network backbones are used at any stage. It simultaneously analyzes both the **visual face stream** and **audio Mel-spectrogram stream** of a video, fusing them through a custom **Symmetric Cross-Attention** mechanism to detect inconsistencies introduced by AI generation tools.

### Key Design Principles

| Principle | Decision | Rationale |
|---|---|---|
| No Pre-trained Backbone | Custom DS-SE CNN | Preserves academic novelty; no ImageNet bias |
| Multimodal | Visual + Audio | Deepfakes often fail on audio-visual sync |
| Per-Epoch Resampling | 50/50 balanced | Prevents class imbalance gradient bias |
| Dense Extraction | 16 chunks/video | Multiplies dataset 16× without new downloads |
| Subtype Balance | 3 equal fake categories | Forces model to learn ALL manipulation types |
| Clean Evaluation | Augmentation off at test time | Accurate, unbiased metrics |

### Dataset
- **Source:** FakeAVCeleb v1.2 (~21,500 videos)
- **Fake Subtypes Covered:**
  - `FakeVideo-FakeAudio` — Wav2Lip: full face + voice replacement
  - `FakeVideo-RealAudio` — Face-swap only (genuine audio preserved)
  - `RealVideo-FakeAudio` — Voice cloning only (genuine face preserved)

---

## 2. Dataset Pipeline

### File: `src/build_dataset.py`

#### Step 1 — Video Discovery
All `.mp4` files under `FakeAVCeleb_v1.2/` are recursively discovered and globally shuffled with `random.seed(42)` for reproducibility. The label is determined **exclusively by the folder structure** — the filename is never used.

#### Step 2 — Subtype Classification via Folder Path
```
FakeAVCeleb_v1.2/
├── RealVideo-RealAudio/   → Label 0  (REAL)
├── FakeVideo-FakeAudio/   → Label 1  (subtype: fake_fakeaudio)
├── FakeVideo-RealAudio/   → Label 1  (subtype: fake_realaudio)
└── RealVideo-FakeAudio/   → Label 1  (subtype: real_fakeaudio)
```

> **No filename bias:** The model only ever receives raw pixel arrays (224×224×3). It never sees any folder path, filename, or string identifier. Labels are assigned during extraction only.

#### Step 3 — Subtype-Balanced Extraction Caps

| Category | Target Segments |
|---|---|
| Real (RealVideo-RealAudio) | 8,000 |
| Fake: FakeVideo-FakeAudio | 2,667 |
| Fake: FakeVideo-RealAudio | 2,667 |
| Fake: RealVideo-FakeAudio | 2,666 |
| **Total Fake** | **8,000** |
| **Grand Total** | **16,000** |

Each fake subtype has its own independent counter and cap, ensuring all three manipulation types are equally represented in training. This is critical — earlier models trained only on `FakeVideo-FakeAudio` (Wav2Lip) failed to detect face-swaps with genuine audio.

#### Step 4 — Dense Multi-Frame Extraction (16 Chunks Per Video)

Each video is divided into **16 evenly-spaced temporal segments**. For each:

```
Video (e.g. 10 seconds) → 16 chunks at: 0.3s, 0.9s, 1.6s, 2.2s ... 9.7s

For each chunk:
  ┌─ FACE: MTCNN searches ±15 frames near timestamp
  │         → Crops, resizes to 224×224 → saved as .jpg
  └─ AUDIO: Full audio loaded via MoviePy
            → 3-second window sliced at timestamp
            → Mel-spectrogram (128 bands, 16kHz)
            → Rendered via Matplotlib (default viridis colormap)
            → saved as .png
```

Each segment saved with unique ID: `<speaker_id>_<video_id>_part0` through `_part15`

**Why 16 chunks?** Compared to single-frame extraction (which gave only ~178 real samples), 16-chunk extraction from ~500 real videos yields ~8,000 unique real segments. Each chunk captures different facial expressions, head poses, and audio moments — drastically improving generalization.

#### Step 5 — Progressive Metadata Saving
`metadata.json` is written to disk after every successful video. The script is fully **resumable** — if interrupted, it reads the existing metadata and skips already-processed videos.

---

## 3. Model Architecture

### File: `src/model_architecture.py`

### Component A: Depthwise-Separable Squeeze-and-Excitation (DS-SE) Block

```
INPUT FEATURE MAP
      |
      ├── DepthwiseConv2D (3×3) → BatchNorm → ReLU      [Spatial per-channel filter]
      └── Conv2D (1×1) → BatchNorm                       [Cross-channel mixing]
              |
              ├── GlobalAvgPool → Dense(filters/4, relu) → Dense(filters, sigmoid)
              │         [Squeeze-and-Excitation: learns which channels matter]
              └── Multiply(feature_map × SE_weights) → ReLU
```

**Why DS-SE over standard Conv2D?**
- Depthwise-Separable reduces parameters by ~8× — enables full CPU training
- Squeeze-and-Excitation channels dynamically re-weights feature importance, suppressing compression noise and background artifacts

### Component B: Dual-Stream Feature Extraction

Both Visual (face crop) and Audio (Mel-spectrogram) inputs pass through **identical, independent** 5-layer pipelines:

```
INPUT: 224×224×3
      │
      Conv2D(32, 3×3, stride=2) → BatchNorm → ReLU     → 112×112×32
      │
      DS-SE Block(64,  stride=2)                         → 56×56×64
      │
      DS-SE Block(128, stride=2)                         → 28×28×128
      │
      DS-SE Block(256, stride=2)                         → 14×14×256
      │
      DS-SE Block(512, stride=2)                         → 7×7×512
      │
      Reshape → 49 Spatial Tokens × 512 Dimensions
```

The 7×7 spatial grid is reshaped into **49 patch tokens**, each a 512-dimensional feature vector describing a local spatial region — analogous to Vision Transformer (ViT) patch tokens.

### Component C: Symmetric Cross-Attention Fusion

The novel core of TruthLens. Both modalities query each other simultaneously:

```
Visual Tokens (49×512)                    Audio Tokens (49×512)
        │                                         │
        ├──── Visual ATTENDS Audio ───────────────┤
        │     Q=Visual, K=V=Audio                 │
        │     4 attention heads, key_dim=128       │
        │     "Does each face region align          │
        │      with the spoken audio rhythm?"      │
        │                                         │
        └──── Audio ATTENDS Visual ───────────────┤
              Q=Audio, K=V=Visual
              4 attention heads, key_dim=128
              "Does each audio moment align
               with the face it corresponds to?"
```

Outputs are Global-Average-Pooled and concatenated:

```
[v2a_pooled (512) ‖ a2v_pooled (512)] → 1024-dim fused vector
      │
      BatchNormalization
      │
      Dense(512, relu) + L2(0.001) + Dropout(0.5)
      │
      Dense(64, relu) + Dropout(0.3)
      │
      Dense(1, sigmoid) → Deepfake Probability
                          0.0 = Authentic | 1.0 = Deepfake
```

### Parameter Summary

| Layer Group | Output Shape | ~Parameters |
|---|---|---|
| Stem Conv2D ×2 streams | 112×112×32 | ~1,800 |
| DS-SE Blocks ×4 ×2 streams | 7×7×512 | ~2.1M |
| Multi-Head Attention ×2 | 49×512 | ~2.1M |
| Classification Head | 1 | ~540K |
| **Total** | | **~4.7M** |

---

## 4. Training Strategy

### File: `src/train.py`

#### Step 1 — Stratified 80/20 Train/Validation Split
Applied separately to Real and Fake pools to guarantee perfect balance:

```
Real Pool (8,000)  →  Train: 6,400  |  Validation: 1,600
Fake Pool (8,000)  →  Train: 6,400  |  Validation: 1,600
Total              →  Train: 12,800 |  Validation: 3,200
```

#### Step 2 — Dynamic Balanced Per-Epoch Resampling

```python
SAMPLE_SIZE_PER_EPOCH = 4000
# Each epoch: 2,000 randomly sampled Real + 2,000 randomly sampled Fake
```

`BalancedResampleCallback` reshuffles and redraws a fresh balanced 4,000-sample subset at the start of every epoch. This ensures the model never memorizes a fixed order and sees maximum diversity across all 100 epochs.

#### Step 3 — Dynamic Data Augmentation (Training Only)

Applied **only during training** (`is_training=True`). Validation and testing always use clean, unaugmented images.

| Augmentation | Probability | Purpose |
|---|---|---|
| Horizontal Flip | 50% | Removes left/right facial position bias |
| Gamma Shift (0.7–1.3) | 30% | Simulates different lighting conditions |
| Gaussian Blur (3/5/7 kernel) | 35% | Simulates video compression artifacts |
| Uniform Pixel Noise (±20) | 25% | Simulates low-quality camera grain |

#### Step 4 — Cosine Annealing Learning Rate Schedule

```
Initial LR: 3×10⁻⁴
      │
      CosineDecay over 100 epochs × steps_per_epoch
      │      (Smoothly decays LR following a cosine curve)
      │      (No abrupt cuts — allows model to keep refining)
      │
      Floor LR: 1×10⁻⁶ (alpha parameter)
```

**Why CosineDecay over ReduceLROnPlateau?**

ReduceLROnPlateau cuts the LR abruptly when loss stagnates — this can cause premature convergence (observed in earlier runs: LR cut to 6.25e-6 by epoch 21). CosineDecay smoothly decreases the LR across all 100 epochs, allowing the model to continuously refine weights without sudden gradient collapse.

#### Step 5 — Callbacks

| Callback | Configuration |
|---|---|
| `ModelCheckpoint` | `monitor=val_auc, mode=max` — saves only when AUC improves |
| `EarlyStopping` | `patience=15, monitor=val_auc` — stops and restores best weights |

#### Step 6 — Automated Test Evaluation

After training completes, the best-checkpoint model is automatically evaluated on the held-out 20% test pool:
- Full `classification_report` (Precision, Recall, F1 per class)
- Confusion matrix saved to `models/confusion_matrix.png`

---

## 5. Inference Pipeline

### Files: `src/app.py` (UI), `src/test.py` (CLI)

#### Ensemble Temporal Inference (5-Chunk Average)

Single-frame inference is unreliable — different timestamps yield vastly different feature activations. TruthLens uses a **5-chunk ensemble**:

```
Input Video
      │
      ├── Measure total duration
      ├── Sample 5 evenly-spaced timestamps: t₁, t₂, t₃, t₄, t₅
      │
      ├── For each timestamp:
      │       ├── MTCNN face detection within ±15 frames of timestamp
      │       │       → 224×224×3 face array (RGB, normalized /255)
      │       └── Full audio → 3-second slice at timestamp
      │               → Mel-spectrogram with DEFAULT colormap
      │               → 224×224×3 spectrogram array (must match training colormap!)
      │
      ├── model.predict × 5 → [p₁, p₂, p₃, p₄, p₅]
      └── Final Score = mean([p₁, p₂, p₃, p₄, p₅])
                  │
           > 0.40 → 🚨 DEEPFAKE DETECTED
           ≤ 0.40 → ✅ AUTHENTIC MEDIA
```

> **Critical Implementation Note:** The spectrogram colormap in inference must exactly match the training pipeline. Training uses Matplotlib's **default colormap (viridis)**. Using any other colormap (e.g. `cmap='magma'`) causes catastrophic score collapse — fake videos score as low as 0.003 instead of 0.6+ because the model has never seen that color distribution.

---

## 6. Web Interface

### File: `src/app.py`

Built with **Streamlit** — a premium dark-mode UI with glassmorphism styling.

**Features:**
- Drag-and-drop upload for `.mp4`, `.mov`, `.avi`
- Live per-chunk analysis status bar
- Side-by-side face crop + Mel-spectrogram visualizer
- Chunk score debug panel showing all 5 predictions with color coding
- Animated verdict card (pulsing red 🚨 or green ✅) with confidence %

**Launch:**
```powershell
python -m streamlit run src\app.py
```

---

## 7. Results & Benchmarks

### Final Model Performance (v3.0)

| Metric | Value |
|---|---|
| **Overall Accuracy** | **94%** |
| Real Precision | 0.93 |
| Real Recall | 0.96 |
| Fake Precision | 0.95 |
| Fake Recall | 0.93 |
| Macro F1-Score | 0.94 |
| Test Set Size | 3,192 segments |

### Progression Over Development

| Version | Changes | Accuracy |
|---|---|---|
| v1.0 | Basic custom architecture, 178 real samples | 50% (random) |
| v1.1 | Fixed shuffle bug, clean eval pipeline | 54% → metric now valid |
| v1.2 | ReduceLROnPlateau, augmentation, 8-chunk extraction | 77% |
| v1.3 | Deeper DS-SE (512ch), BatchNorm, fixed LR schedule | 79% |
| v2.0 | Subtype-balanced fake categories (FF/FR/RF) | 81% → 83% |
| v2.1 | Fixed spectrogram colormap mismatch in inference | UI now working |
| **v3.0** | **16-chunk extraction (16k segments), CosineDecay, 100 epochs** | **94%** |

### Known Limitations

| Scenario | Behavior | Reason |
|---|---|---|
| Sports/outdoor real video | Higher false positive risk | Domain shift — model trained only on celebrity talking-head videos |
| Multi-person real video | Higher false positive risk | MTCNN may detect an off-angle face that resembles blending artifacts |
| FakeVideo-RealAudio (borderline) | Harder to detect | No audio artifacts; pure visual manipulation |

---

## 8. Architecture Diagram

```
═══════════════════════════════════════════════════════════════════════════════
                   TRUTHLENS MULTIMODAL ARCHITECTURE — v3.0
═══════════════════════════════════════════════════════════════════════════════

     [ VISUAL STREAM ]                            [ AUDIO STREAM ]
     Face Crop 224×224×3                      Mel-Spectrogram 224×224×3
           │                                           │
     +------------------+                     +------------------+
     | Conv2D Stem      |                     | Conv2D Stem      |
     | 112×112×32       |                     | 112×112×32       |
     +------------------+                     +------------------+
           │                                           │
     +------------------+                     +------------------+
     | DS-SE Block (64) |                     | DS-SE Block (64) |
     |   56×56×64       |                     |   56×56×64       |
     +------------------+                     +------------------+
           │                                           │
     +-------------------+                    +-------------------+
     | DS-SE Block (128) |                    | DS-SE Block (128) |
     |   28×28×128       |                    |   28×28×128       |
     +-------------------+                    +-------------------+
           │                                           │
     +-------------------+                    +-------------------+
     | DS-SE Block (256) |                    | DS-SE Block (256) |
     |   14×14×256       |                    |   14×14×256       |
     +-------------------+                    +-------------------+
           │                                           │
     +-------------------+                    +-------------------+
     | DS-SE Block (512) |                    | DS-SE Block (512) |
     |    7×7×512        |                    |    7×7×512        |
     +-------------------+                    +-------------------+
           │                                           │
     [49 tokens × 512]                       [49 tokens × 512]
           │                                           │
           │___________________________________________│
                                 │
           ╔════════════════════════════════════════╗
           ║     SYMMETRIC CROSS-ATTENTION FUSION   ║
           ║                                        ║
           ║   Visual→Audio    │   Audio→Visual     ║
           ║   Q=V, K=V=A      │   Q=A, K=V=V      ║
           ║   4 heads         │   4 heads          ║
           ║   key_dim=128     │   key_dim=128      ║
           ╚════════════════════════════════════════╝
                                 │
                     [GlobalAveragePool1D × 2]
                                 │
                     [Concatenate → 1024-dim]
                                 │
                     [BatchNormalization]
                                 │
                     [Dense(512) + Dropout(0.5)]
                                 │
                     [Dense(64)  + Dropout(0.3)]
                                 │
                     [Dense(1,  sigmoid)]
                                 │
             ╔════════════════════════════════╗
             ║   Score > 0.40 → DEEPFAKE 🚨  ║
             ║   Score ≤ 0.40 → AUTHENTIC ✅  ║
             ╚════════════════════════════════╝
```

---

## 9. Project Evolution Timeline

| Date | Milestone |
|---|---|
| Session 1 | Designed custom DS-SE + Cross-Attention architecture from scratch |
| Session 2 | Built `build_dataset.py` with MTCNN face detection + Mel-spectrogram pipeline |
| Session 3 | Deployed `train.py` with balanced sampling; achieved first valid 54% baseline |
| Session 4 | Fixed train/val shuffle bug; added augmentation; reached 77% |
| Session 5 | Deepened architecture to 512-ch; expanded epoch sampling to 2,000 |
| Session 6 | Added subtype-balanced extraction (FF, FR, RF); reached 83% |
| Session 7 | Built Streamlit UI (`app.py`) with 5-chunk ensemble inference |
| Session 8 | Diagnosed and fixed spectrogram colormap mismatch (magma vs viridis) |
| Session 9 | Doubled chunks to 16/video; replaced LR schedule with CosineDecay; **reached 94%** |

---

*TruthLens v3.0 — 100% Custom Architecture | TensorFlow/Keras + PyTorch (MTCNN) | FakeAVCeleb v1.2 | No Pre-trained Weights*

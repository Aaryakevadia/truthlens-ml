import os
import sys
import cv2
import json
import numpy as np
import tensorflow as tf
import random

sys.path.insert(0, os.path.dirname(__file__))
from model_architecture_v2 import build_truthlens_v2, unfreeze_top_layers

# =================CONFIGURATION=================
FACES_DIR       = "data/faces"
SPECS_DIR       = "data/spectrograms"
METADATA_PATH   = "data/metadata.json"
MODEL_SAVE_PATH = "models/truthlens_v2_best.keras"

BATCH_SIZE           = 8
PHASE1_EPOCHS        = 30    # Frozen EfficientNet backbone
PHASE2_EPOCHS        = 70    # Fine-tune top backbone layers
SAMPLE_SIZE_PER_EPOCH = 4000  # 2k real + 2k fake per epoch
SIZE                 = 224
UNFREEZE_TOP_LAYERS  = 50    # How many EfficientNet layers to unfreeze in Phase 2
# ===============================================


class TruthLensDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, video_ids, labels_dict, batch_size=8, shuffle=True, is_training=True, **kwargs):
        super().__init__(**kwargs)
        self.video_ids   = video_ids
        self.labels_dict = labels_dict
        self.batch_size  = batch_size
        self.shuffle     = shuffle
        self.is_training = is_training
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.video_ids) / self.batch_size))

    def __getitem__(self, index):
        indexes   = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        batch_ids = [self.video_ids[k] for k in indexes]

        X_visual = np.zeros((self.batch_size, SIZE, SIZE, 3), dtype=np.float32)
        X_audio  = np.zeros((self.batch_size, SIZE, SIZE, 3), dtype=np.float32)
        y        = np.zeros((self.batch_size,), dtype=np.float32)

        for i, vid_id in enumerate(batch_ids):
            face_path = os.path.join(FACES_DIR, f"{vid_id}.jpg")
            img = cv2.imread(face_path)
            if img is not None:
                img = cv2.resize(img, (SIZE, SIZE))
                if self.is_training:
                    if random.random() > 0.5:
                        img = cv2.flip(img, 1)
                    if random.random() > 0.7:
                        gamma = random.uniform(0.7, 1.3)
                        lut = np.array([np.clip(pow(k / 255.0, gamma) * 255.0, 0, 255)
                                        for k in range(256)], dtype=np.uint8)
                        img = cv2.LUT(img, lut)
                    if random.random() > 0.65:
                        k = random.choice([3, 5, 7])
                        img = cv2.GaussianBlur(img, (k, k), 0)
                    if random.random() > 0.75:
                        noise = np.random.uniform(-20, 20, img.shape).astype(np.int16)
                        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
                # EfficientNet expects inputs preprocessed via its preprocess_input
                img = tf.keras.applications.efficientnet.preprocess_input(img * 255.0)
                X_visual[i] = img

            spec_path = os.path.join(SPECS_DIR, f"{vid_id}.png")
            spec = cv2.imread(spec_path)
            if spec is not None:
                spec = cv2.resize(spec, (SIZE, SIZE))
                spec = cv2.cvtColor(spec, cv2.COLOR_BGR2RGB) / 255.0
                X_audio[i] = spec

            y[i] = self.labels_dict[vid_id]

        return {"visual_input": X_visual, "audio_input": X_audio}, y

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.video_ids))
        if self.shuffle:
            np.random.shuffle(self.indexes)


def get_balanced_subset(real_pool, fake_pool, num_each):
    reals = random.sample(real_pool, min(num_each, len(real_pool)))
    fakes = random.sample(fake_pool, min(num_each, len(fake_pool)))
    combined = reals + fakes
    random.shuffle(combined)
    return combined


def train_model():
    # --- Load metadata ---
    try:
        with open(METADATA_PATH, 'r') as f:
            metadata = json.load(f)
    except Exception as e:
        print(f"Error loading metadata: {e}")
        return

    all_vids = [
        vid for vid in metadata
        if os.path.exists(os.path.join(FACES_DIR, f"{vid}.jpg"))
        and os.path.exists(os.path.join(SPECS_DIR, f"{vid}.png"))
    ]
    print(f"Total segments: {len(all_vids)}")

    real_vids = [v for v in all_vids if metadata[v] == 0]
    fake_vids = [v for v in all_vids if metadata[v] == 1]
    print(f"Real: {len(real_vids)} | Fake: {len(fake_vids)}")

    if not real_vids or not fake_vids:
        print("Need both real and fake segments.")
        return

    random.seed(42)
    random.shuffle(real_vids)
    random.shuffle(fake_vids)

    # 70 / 15 / 15 stratified split
    r_train = int(len(real_vids) * 0.70);  r_val = int(len(real_vids) * 0.85)
    f_train = int(len(fake_vids) * 0.70);  f_val = int(len(fake_vids) * 0.85)

    train_real = real_vids[:r_train];   val_real  = real_vids[r_train:r_val];   test_real  = real_vids[r_val:]
    train_fake = fake_vids[:f_train];   val_fake  = fake_vids[f_train:f_val];   test_fake  = fake_vids[f_val:]

    half_sample  = min(SAMPLE_SIZE_PER_EPOCH // 2, len(train_real))
    train_subset = get_balanced_subset(train_real, train_fake, half_sample)

    val_half     = min(len(val_real), len(val_fake))
    val_subset   = get_balanced_subset(val_real, val_fake, val_half)

    test_half    = min(len(test_real), len(test_fake))
    test_subset  = get_balanced_subset(test_real, test_fake, test_half)

    print(f"Train/epoch: {len(train_subset)} | Val: {len(val_subset)} | Test: {len(test_subset)}")

    train_gen = TruthLensDataGenerator(train_subset, metadata, BATCH_SIZE, shuffle=True,  is_training=True)
    val_gen   = TruthLensDataGenerator(val_subset,   metadata, BATCH_SIZE, shuffle=False, is_training=False)
    test_gen  = TruthLensDataGenerator(test_subset,  metadata, BATCH_SIZE, shuffle=False, is_training=False)

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

    class BalancedResampleCallback(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            if epoch > 0:
                new_subset = get_balanced_subset(train_real, train_fake, half_sample)
                train_gen.video_ids = new_subset
                train_gen.on_epoch_end()

    # ==========================================
    # PHASE 1 — Frozen backbone, train head
    # ==========================================
    print("\n========== PHASE 1: Frozen EfficientNet Backbone ==========")
    model = build_truthlens_v2(freeze_backbone=True)

    lr1 = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=3e-4,
        decay_steps=PHASE1_EPOCHS * len(train_gen),
        alpha=1e-6 / 3e-4
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr1),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )

    callbacks_p1 = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_SAVE_PATH, save_best_only=True, monitor="val_auc", mode="max"
        ),
        tf.keras.callbacks.EarlyStopping(
            patience=10, monitor="val_auc", mode="max", restore_best_weights=True
        ),
        BalancedResampleCallback()
    ]

    model.fit(train_gen, validation_data=val_gen, epochs=PHASE1_EPOCHS, callbacks=callbacks_p1)

    # ==========================================
    # PHASE 2 — Unfreeze top EfficientNet layers
    # ==========================================
    print("\n========== PHASE 2: Fine-tuning Top EfficientNet Layers ==========")
    unfreeze_top_layers(model, num_layers=UNFREEZE_TOP_LAYERS)

    lr2 = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=5e-5,
        decay_steps=PHASE2_EPOCHS * len(train_gen),
        alpha=1e-6 / 5e-5
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr2),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )

    callbacks_p2 = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_SAVE_PATH, save_best_only=True, monitor="val_auc", mode="max"
        ),
        tf.keras.callbacks.EarlyStopping(
            patience=15, monitor="val_auc", mode="max", restore_best_weights=True
        ),
        BalancedResampleCallback()
    ]

    model.fit(train_gen, validation_data=val_gen, epochs=PHASE2_EPOCHS, callbacks=callbacks_p2)

    print(f"\nTraining complete. Best model saved to: {MODEL_SAVE_PATH}")

    # ==========================================
    # EVALUATION on held-out test set
    # ==========================================
    print("\n===============================")
    print("    RUNNING TEST SET METRICS    ")
    print("===============================\n")

    best_model = tf.keras.models.load_model(MODEL_SAVE_PATH, compile=False)

    y_pred_probs = best_model.predict(test_gen, verbose=1)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()

    y_true = []
    for i in range(len(test_gen)):
        batch_ids = test_gen.video_ids[i * test_gen.batch_size:(i + 1) * test_gen.batch_size]
        y_true.extend([metadata[vid] for vid in batch_ids])
    y_true = np.array(y_true)

    from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["Real", "Fake"], zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Real", "Fake"])
    fig, ax = plt.subplots(figsize=(7, 5))
    disp.plot(ax=ax, cmap='Blues')
    plt.title("TruthLens v2 — Test Set Confusion Matrix")
    cm_path = os.path.join(os.path.dirname(MODEL_SAVE_PATH), 'confusion_matrix_v2.png')
    plt.savefig(cm_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"\nConfusion matrix saved to: {cm_path}")


if __name__ == "__main__":
    train_model()

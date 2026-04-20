import os
import cv2
import json
import numpy as np
import tensorflow as tf
from model_architecture import build_truthlens_model
import random

# =================CONFIGURATION=================
FACES_DIR = "data/faces"
SPECS_DIR = "data/spectrograms"
METADATA_PATH = "data/metadata.json"
MODEL_SAVE_PATH = "models/truthlens_custom_best.keras"

BATCH_SIZE = 8
EPOCHS = 100
SAMPLE_SIZE_PER_EPOCH = 4000 # Doubled to match 16k segment dataset
SIZE = 224
# ===============================================

class TruthLensDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, video_ids, labels_dict, batch_size=8, shuffle=True, is_training=True, **kwargs):
        super().__init__(**kwargs)
        self.video_ids = video_ids
        self.labels_dict = labels_dict
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.is_training = is_training
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.video_ids) / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
        batch_ids = [self.video_ids[k] for k in indexes]

        X_visual = np.zeros((self.batch_size, SIZE, SIZE, 3), dtype=np.float32)
        X_audio = np.zeros((self.batch_size, SIZE, SIZE, 3), dtype=np.float32)
        y = np.zeros((self.batch_size), dtype=np.float32)

        for i, vid_id in enumerate(batch_ids):
            face_path = os.path.join(FACES_DIR, f"{vid_id}.jpg")
            img = cv2.imread(face_path)
            if img is not None:
                img = cv2.resize(img, (SIZE, SIZE))
                # ====== DYNAMIC DATA AUGMENTATION ======
                if self.is_training:
                    # Horizontally flip exactly half the time
                    if random.random() > 0.5:
                        img = cv2.flip(img, 1)
                    
                    # Apply slight random gamma brightness/contrast shift
                    if random.random() > 0.7:
                        gamma = random.uniform(0.7, 1.3)
                        lookUpTable = np.empty((1,256), np.uint8)
                        for k in range(256):
                            lookUpTable[0,k] = np.clip(pow(k / 255.0, gamma) * 255.0, 0, 255)
                        img = cv2.LUT(img, lookUpTable)
                        
                    # Apply heavy Gaussian Blur (Simulates web compression)
                    if random.random() > 0.65:
                        k_size = random.choice([3, 5, 7])
                        img = cv2.GaussianBlur(img, (k_size, k_size), 0)
                        
                    # Inject random uniform pixel noise
                    if random.random() > 0.75:
                        noise = np.random.uniform(-20, 20, img.shape).astype(np.int16)
                        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                # =======================================

                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
                X_visual[i,] = img
            
            spec_path = os.path.join(SPECS_DIR, f"{vid_id}.png")
            spec = cv2.imread(spec_path)
            if spec is not None:
                spec = cv2.resize(spec, (SIZE, SIZE))
                spec = cv2.cvtColor(spec, cv2.COLOR_BGR2RGB) / 255.0
                X_audio[i,] = spec
            
            y[i] = self.labels_dict[vid_id]

        return {"visual_input": X_visual, "audio_input": X_audio}, y

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.video_ids))
        if self.shuffle:
            np.random.shuffle(self.indexes)

def train_model():
    try:
        with open(METADATA_PATH, 'r') as f:
            metadata = json.load(f)
    except Exception as e:
        print(f"Error loading metadata: {e}")
        return
    
    all_vids = [vid for vid in metadata.keys() 
                       if os.path.exists(os.path.join(FACES_DIR, f"{vid}.jpg")) and 
                          os.path.exists(os.path.join(SPECS_DIR, f"{vid}.png"))]
    
    print(f"Total fully extracted videos found: {len(all_vids)}")

    # 1. SPLIT INTO SEPARATE POOLS TO FIX IMBALANCE
    real_vids = [vid for vid in all_vids if metadata[vid] == 0]
    fake_vids = [vid for vid in all_vids if metadata[vid] == 1]
    
    print(f"Breakdown -> Real: {len(real_vids)} | Fake: {len(fake_vids)}")

    if len(real_vids) == 0 or len(fake_vids) == 0:
        print("Need at least some extracted videos of BOTH types to train!")
        return

    random.seed(42)
    random.shuffle(real_vids)
    random.shuffle(fake_vids)

    # 2. STRATIFIED TRAIN/VAL/TEST SPLIT (70% / 15% / 15%)
    split_real_train = int(len(real_vids) * 0.70)
    split_real_val   = int(len(real_vids) * 0.85)
    split_fake_train = int(len(fake_vids) * 0.70)
    split_fake_val   = int(len(fake_vids) * 0.85)

    train_real_pool = real_vids[:split_real_train]
    val_real_pool   = real_vids[split_real_train:split_real_val]
    test_real_pool  = real_vids[split_real_val:]

    train_fake_pool = fake_vids[:split_fake_train]
    val_fake_pool   = fake_vids[split_fake_train:split_fake_val]
    test_fake_pool  = fake_vids[split_fake_val:]

    # 3. BALANCED SAMPLING LOGIC
    # Cap the half-sample if we don't have 250 real videos yet
    half_sample = min(SAMPLE_SIZE_PER_EPOCH // 2, len(train_real_pool))

    def get_balanced_subset(real_pool, fake_pool, num_each):
        # Gracefully handle if requested 'num_each' is greater than what's available
        reals = random.sample(real_pool, min(num_each, len(real_pool)))
        fakes = random.sample(fake_pool, min(num_each, len(fake_pool)))
        combined = reals + fakes
        random.shuffle(combined)
        return combined

    # Get perfectly 50/50 datasets
    train_subset = get_balanced_subset(train_real_pool, train_fake_pool, half_sample)
    
    val_half = min(len(val_real_pool), len(val_fake_pool))
    val_subset = get_balanced_subset(val_real_pool, val_fake_pool, val_half)

    test_half = min(len(test_real_pool), len(test_fake_pool))
    test_subset = get_balanced_subset(test_real_pool, test_fake_pool, test_half)

    print(f"Selected {len(train_subset)} balanced videos/epoch | Val: {len(val_subset)} | Test: {len(test_subset)}")

    train_gen = TruthLensDataGenerator(train_subset, metadata, batch_size=BATCH_SIZE, shuffle=True, is_training=True)
    val_gen   = TruthLensDataGenerator(val_subset,   metadata, batch_size=BATCH_SIZE, shuffle=False, is_training=False)
    test_gen  = TruthLensDataGenerator(test_subset,  metadata, batch_size=BATCH_SIZE, shuffle=False, is_training=False)

    model = build_truthlens_model()
    # Cosine Decay: smooth LR decay over full 100 epochs — better than step-wise plateau
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=3e-4,
        decay_steps=EPOCHS * len(train_gen),
        alpha=1e-6 / 3e-4  # Floor LR = initial_lr * alpha = 1e-6
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )

    class BalancedResampleCallback(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            if epoch > 0:
                print(f"\nResampling {len(train_subset)} 50/50 balanced videos for Epoch {epoch+1}...")
                new_train_subset = get_balanced_subset(train_real_pool, train_fake_pool, half_sample)
                train_gen.video_ids = new_train_subset
                train_gen.on_epoch_end()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(MODEL_SAVE_PATH, save_best_only=True, monitor="val_auc", mode="max"),
        tf.keras.callbacks.EarlyStopping(patience=15, monitor="val_auc", mode="max", restore_best_weights=True),
        BalancedResampleCallback()
    ]

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    
    print("Starting perfectly-balanced training loop...")
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks
    )
    print("Training finished! Best model saved to:", MODEL_SAVE_PATH)
    
    # ==========================================
    # 6. AUTOMATED TESTING / EVALUATION PHASE
    # ==========================================
    print("\n===============================")
    print("    RUNNING TEST SET METRICS    ")
    print("===============================\n")
    
    # Load the absolute best weights the script found during training
    best_model = tf.keras.models.load_model(MODEL_SAVE_PATH, compile=False)
    
    # Run bulk predictions on the fully held-out 15% test set (never seen during training or model selection)
    print("Evaluating on unseen testing data...")
    y_pred_probs = best_model.predict(test_gen, verbose=1)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()

    y_true = []
    for i in range(len(test_gen)):
        batch_ids = test_gen.video_ids[i * test_gen.batch_size : (i + 1) * test_gen.batch_size]
        y_true.extend([metadata[vid] for vid in batch_ids])
        
    y_true = np.array(y_true)
    
    from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    print("\nClassification Report (Accuracy, Precision, Recall, F1):")
    report = classification_report(y_true, y_pred, target_names=["Real", "Fake"], zero_division=0)
    print(report)
    
    # Build and Save Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Real", "Fake"])
    
    fig, ax = plt.subplots(figsize=(7, 5))
    disp.plot(ax=ax, cmap='Blues')
    plt.title("TruthLens Unseen Data Confusion Matrix")
    
    cm_path = os.path.join(os.path.dirname(MODEL_SAVE_PATH), 'confusion_matrix.png')
    plt.savefig(cm_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"\n✅ Confusion matrix automatically plotted and saved to: {cm_path}")


if __name__ == "__main__":
    train_model()

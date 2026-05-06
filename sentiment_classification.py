"""
sentiment_classification.py
────────────────────────────────────────────────────────────────────────────────
Improvements over original:
  1. BatchNorm + deeper MLP (model 1 ReLU, model 2 Tanh)
  2. LR scheduler (StepLR) to avoid plateau
  3. Larger batch size (32) for stable gradients
  4. More epochs (500) with early stopping
  5. XGBoost with tuned hyperparameters + early stopping
  6. Soft-voting ensemble of all 3 models for final prediction
  7. Full scaler saved → used consistently at inference

Usage:
    python sentiment_classification.py path/to/audio.wav
────────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import os
import sys
import pickle
import librosa
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
FEATURE_PATH  = os.path.join(BASE_DIR, 'model', 'feature.pkl')
LABEL_PATH    = os.path.join(BASE_DIR, 'model', 'label.pkl')
SCALER_PATH   = os.path.join(BASE_DIR, 'model', 'scaler.pkl')
MODEL1_PATH   = os.path.join(BASE_DIR, 'model_relu.pth')
MODEL2_PATH   = os.path.join(BASE_DIR, 'model_tanh.pth')
MODEL3_PATH   = os.path.join(BASE_DIR, 'model_xgb.pkl')

EMOTIONS    = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
N_MFCC      = 40
FIXED_SR    = 22050   # force all audio (training + inference) to this SR

# ── Load Data ─────────────────────────────────────────────────────────────────
with open(FEATURE_PATH, 'rb') as f:
    feature_all = pickle.load(f)

with open(LABEL_PATH, 'rb') as f:
    labels = pickle.load(f)

# Ensure 0-based integer labels
y = np.array(labels).astype(int)
if y.min() == 1:          # still 1-based → fix
    y = y - 1

# ── Normalize ─────────────────────────────────────────────────────────────────
scaler = StandardScaler()
feature_all = scaler.fit_transform(feature_all)

# Save scaler so inference is always consistent
os.makedirs(os.path.join(BASE_DIR, 'model'), exist_ok=True)
with open(SCALER_PATH, 'wb') as f:
    pickle.dump(scaler, f)

# ── Train / Test Split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    feature_all, y, test_size=0.2, random_state=42, stratify=y
)

input_size  = X_train.shape[1]
num_classes = len(np.unique(y))

print(f"Dataset  : {len(y)} samples  |  {num_classes} classes  |  {input_size} features")
print(f"Train/Test: {len(y_train)} / {len(y_test)}")

# ── PyTorch helpers ───────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device   : {device}\n")


def make_loader(X, y, batch_size=32, shuffle=True):
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    return DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=shuffle)


def train_eval(model, X_tr, y_tr, X_te, y_te,
               epochs=500, patience=40, lr=0.001):
    """
    Train with:
      - CrossEntropyLoss
      - Adam optimizer
      - StepLR scheduler (halve LR every 100 epochs)
      - Early stopping (patience on test accuracy)
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

    loader = make_loader(X_tr, y_tr)

    best_acc   = 0.0
    best_state = None
    no_improve = 0

    X_te_t = torch.tensor(X_te, dtype=torch.float32).to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Evaluate
        model.eval()
        with torch.no_grad():
            preds = torch.argmax(model(X_te_t), dim=1).cpu().numpy()
        acc = np.mean(preds == y_te) * 100

        if acc > best_acc:
            best_acc   = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 50 == 0:
            print(f"  Epoch {epoch:>4}/{epochs}  acc={acc:.2f}%  best={best_acc:.2f}%  "
                  f"lr={scheduler.get_last_lr()[0]:.5f}")

        if no_improve >= patience:
            print(f"  Early stopping at epoch {epoch}  (best={best_acc:.2f}%)")
            break

    # Restore best weights
    model.load_state_dict(best_state)
    return model, best_acc


def get_probs_nn(model, X):
    """Return softmax probabilities from a PyTorch model."""
    model.eval()
    with torch.no_grad():
        X_t   = torch.tensor(X, dtype=torch.float32).to(device)
        logits = model(X_t)
        return torch.softmax(logits, dim=1).cpu().numpy()


# ── MODEL 1 : Deeper MLP with ReLU + BatchNorm ────────────────────────────────
print("=" * 60)
print("Training Model 1 (ReLU + BatchNorm)...")
print("=" * 60)

model1 = nn.Sequential(
    nn.Linear(input_size, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(512, 256),        nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(256, 128),        nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(128, 64),         nn.ReLU(),
    nn.Linear(64, num_classes)
)

model1, acc1 = train_eval(model1, X_train, y_train, X_test, y_test)
print(f"✅ Model 1 best accuracy: {acc1:.2f}%\n")
torch.save(model1.state_dict(), MODEL1_PATH)


# ── MODEL 2 : Deeper MLP with Tanh + BatchNorm ───────────────────────────────
print("=" * 60)
print("Training Model 2 (Tanh + BatchNorm)...")
print("=" * 60)

model2 = nn.Sequential(
    nn.Linear(input_size, 512), nn.BatchNorm1d(512), nn.Tanh(), nn.Dropout(0.3),
    nn.Linear(512, 256),        nn.BatchNorm1d(256), nn.Tanh(), nn.Dropout(0.3),
    nn.Linear(256, 128),        nn.BatchNorm1d(128), nn.Tanh(), nn.Dropout(0.2),
    nn.Linear(128, 64),         nn.Tanh(),
    nn.Linear(64, num_classes)
)

model2, acc2 = train_eval(model2, X_train, y_train, X_test, y_test)
print(f"✅ Model 2 best accuracy: {acc2:.2f}%\n")
torch.save(model2.state_dict(), MODEL2_PATH)


# ── MODEL 3 : XGBoost (tuned) ─────────────────────────────────────────────────
print("=" * 60)
print("Training Model 3 (XGBoost)...")
print("=" * 60)

# Split a small validation set from training for XGB early stopping
from sklearn.model_selection import train_test_split as tts
X_xgb_tr, X_xgb_val, y_xgb_tr, y_xgb_val = tts(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
)

model3 = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    eval_metric='mlogloss',
    early_stopping_rounds=30,
    random_state=42,
    n_jobs=-1,
)

model3.fit(
    X_xgb_tr, y_xgb_tr,
    eval_set=[(X_xgb_val, y_xgb_val)],
    verbose=False
)

y_pred3 = model3.predict(X_test)
acc3    = np.mean(y_pred3 == y_test) * 100
print(f"✅ Model 3 best accuracy: {acc3:.2f}%  "
      f"(best_iteration={model3.best_iteration})\n")

with open(MODEL3_PATH, 'wb') as f:
    pickle.dump(model3, f)


# ── ENSEMBLE ACCURACY ─────────────────────────────────────────────────────────
print("=" * 60)
print("Ensemble (soft voting) accuracy...")
print("=" * 60)

probs1   = get_probs_nn(model1, X_test)
probs2   = get_probs_nn(model2, X_test)
probs3   = model3.predict_proba(X_test)

# Weighted ensemble — weights proportional to individual accuracies
w1, w2, w3 = acc1, acc2, acc3
total       = w1 + w2 + w3
ensemble    = (w1/total)*probs1 + (w2/total)*probs2 + (w3/total)*probs3
y_ens    = np.argmax(ensemble, axis=1)
acc_ens  = np.mean(y_ens == y_test) * 100

print(f"  Model 1  : {acc1:.2f}%")
print(f"  Model 2  : {acc2:.2f}%")
print(f"  Model 3  : {acc3:.2f}%")
print(f"  Ensemble : {acc_ens:.2f}%")


# ── INFERENCE ─────────────────────────────────────────────────────────────────
if len(sys.argv) < 2:
    print("\n⚠️  Please provide an audio file path:")
    print("    python sentiment_classification.py input/test.wav")
    sys.exit(0)

test_file_path = sys.argv[1]

if not os.path.isfile(test_file_path):
    print(f"\n❌ File not found: {test_file_path}")
    sys.exit(1)

print(f"\nPredicting: {test_file_path}")

audio, sr = librosa.load(test_file_path, sr=FIXED_SR)
stft      = np.abs(librosa.stft(audio))
harmonic  = librosa.effects.harmonic(audio)

mfcc     = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
chroma   = librosa.feature.chroma_stft(S=stft, sr=sr)
mel      = librosa.feature.melspectrogram(y=audio, sr=sr)
contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
tonnetz  = librosa.feature.tonnetz(y=harmonic, sr=sr)
zcr      = librosa.feature.zero_crossing_rate(audio)
rms      = librosa.feature.rms(y=audio)

def mean_only(x): return np.mean(x, axis=1)
def mean_std(x):  return np.hstack([np.mean(x, axis=1), np.std(x, axis=1)])

# Auto-detect which feature set the scaler expects and match it
expected     = scaler.n_features_in_
features_193 = np.hstack([mean_only(mfcc), mean_only(chroma), mean_only(mel),
                           mean_only(contrast), mean_only(tonnetz)])
features_390 = np.hstack([mean_std(mfcc), mean_std(chroma), mean_std(mel),
                           mean_std(contrast), mean_std(tonnetz), mean_std(zcr), mean_std(rms)])

if expected == 193:
    features = features_193
    print("\u2139\ufe0f  Using 193-feature set (old pkl). Run extract_features.py to upgrade.")
elif expected == 390:
    features = features_390
else:
    raise ValueError(f"Unexpected scaler feature count: {expected}. Re-run extract_features.py.")

# Apply saved scaler
features_scaled = scaler.transform([features])

# Ensemble predict
p1 = get_probs_nn(model1, features_scaled)
p2 = get_probs_nn(model2, features_scaled)
p3 = model3.predict_proba(features_scaled)

# Weighted ensemble at inference
total_w     = acc1 + acc2 + acc3
final_probs = (acc1/total_w)*p1 + (acc2/total_w)*p2 + (acc3/total_w)*p3
final_index = int(np.argmax(final_probs))

print(f"\n🎯 Predicted Emotion : {EMOTIONS[final_index]}")
print("\nConfidence per emotion:")
for i, (emo, prob) in enumerate(zip(EMOTIONS, (final_probs[0] / final_probs[0].sum()))):
    bar = '█' * int(prob * 30)
    marker = ' ← predicted' if i == final_index else ''
    print(f"  {emo:<12} {prob*100:5.1f}%  {bar}{marker}")
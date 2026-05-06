"""
extract_features.py
────────────────────────────────────────────────────────────────────────────────
Run this FIRST to rebuild feature.pkl and label.pkl with improved features:
  - Mean + Std for all feature types (doubles temporal information)
  - Zero Crossing Rate (ZCR)
  - RMS Energy
  - Data augmentation (noise, pitch shift, time stretch)

Usage:
    python extract_features.py --data_dir path/to/RAVDESS

Expected folder structure (RAVDESS convention):
    data_dir/
        Actor_01/
            03-01-01-01-01-01-01.wav
            ...
        Actor_02/
            ...

Emotion label is encoded as the 3rd field (1-indexed) in the filename,
values 01–08 → neutral, calm, happy, sad, angry, fearful, disgust, surprised.
Adjust LABEL_FIELD and LABEL_OFFSET below if your dataset differs.
────────────────────────────────────────────────────────────────────────────────
"""

import os
import glob
import pickle
import argparse
import numpy as np
import librosa

# ── Config ────────────────────────────────────────────────────────────────────
LABEL_FIELD  = 2          # 0-indexed field in filename split by '-' that holds the emotion
LABEL_OFFSET = 0          # set to 1 if your labels are already 1-based and you want 0-based output
SAMPLE_RATE  = None       # None = use native SR of each file
N_MFCC       = 40
FIXED_SR     = 22050   # resample everything to this SR — prevents Nyquist errors at inference
OUTPUT_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model')

# ── Feature extraction ────────────────────────────────────────────────────────
def extract_features(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Returns a 1-D feature vector combining mean+std of:
      MFCC (40)  → 80 values
      Chroma     → 24 values
      Mel        → 256 values
      Spectral Contrast → 14 values
      Tonnetz    → 12 values
      ZCR        →  2 values
      RMS        →  2 values
    Total: 390 features (vs ~193 before)
    """
    stft     = np.abs(librosa.stft(audio))
    harmonic = librosa.effects.harmonic(audio)

    mfcc     = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    chroma   = librosa.feature.chroma_stft(S=stft, sr=sr)
    mel      = librosa.feature.melspectrogram(y=audio, sr=sr)
    contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
    tonnetz  = librosa.feature.tonnetz(y=harmonic, sr=sr)
    zcr      = librosa.feature.zero_crossing_rate(audio)
    rms      = librosa.feature.rms(y=audio)

    def mean_std(x):
        return np.hstack([np.mean(x, axis=1), np.std(x, axis=1)])

    return np.hstack([
        mean_std(mfcc),
        mean_std(chroma),
        mean_std(mel),
        mean_std(contrast),
        mean_std(tonnetz),
        mean_std(zcr),
        mean_std(rms),
    ])


# ── Augmentation helpers ──────────────────────────────────────────────────────
def augment_audio(audio: np.ndarray, sr: int):
    """Yields (augmented_audio, sr) for each augmentation strategy."""
    # 1. Add Gaussian noise
    noise = audio + 0.005 * np.random.randn(len(audio))
    yield noise, sr

    # 2. Pitch shift up
    try:
        shifted_up = librosa.effects.pitch_shift(audio, sr=sr, n_steps=2)
        yield shifted_up, sr
    except Exception:
        pass

    # 3. Pitch shift down
    try:
        shifted_dn = librosa.effects.pitch_shift(audio, sr=sr, n_steps=-2)
        yield shifted_dn, sr
    except Exception:
        pass

    # 4. Time stretch slow
    try:
        stretched = librosa.effects.time_stretch(audio, rate=0.9)
        yield stretched, sr
    except Exception:
        pass

    # 5. Time stretch fast
    try:
        stretched = librosa.effects.time_stretch(audio, rate=1.1)
        yield stretched, sr
    except Exception:
        pass


# ── Main ──────────────────────────────────────────────────────────────────────
def main(data_dir: str, augment: bool = True):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    wav_files = sorted(glob.glob(os.path.join(data_dir, '**', '*.wav'), recursive=True))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found under: {data_dir}")

    print(f"Found {len(wav_files)} audio files.")

    features_list = []
    labels_list   = []

    for i, path in enumerate(wav_files):
        filename = os.path.splitext(os.path.basename(path))[0]
        parts    = filename.split('-')

        try:
            label = int(parts[LABEL_FIELD]) - 1 + LABEL_OFFSET  # 0-based
        except (IndexError, ValueError):
            print(f"  [SKIP] Cannot parse label from: {filename}")
            continue

        try:
            audio, sr = librosa.load(path, sr=FIXED_SR)
        except Exception as e:
            print(f"  [SKIP] Cannot load {path}: {e}")
            continue

        # Original
        features_list.append(extract_features(audio, sr))
        labels_list.append(label)

        # Augmented
        if augment:
            for aug_audio, aug_sr in augment_audio(audio, sr):
                features_list.append(extract_features(aug_audio, aug_sr))
                labels_list.append(label)

        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(wav_files)} files  "
                  f"({len(features_list)} samples so far)...")

    feature_all = np.array(features_list, dtype=np.float32)
    labels_arr  = np.array(labels_list,   dtype=np.int32)

    feat_path  = os.path.join(OUTPUT_DIR, 'feature.pkl')
    label_path = os.path.join(OUTPUT_DIR, 'label.pkl')

    with open(feat_path,  'wb') as f: pickle.dump(feature_all, f)
    with open(label_path, 'wb') as f: pickle.dump(labels_arr,  f)

    print(f"\n✅ Done.")
    print(f"   Total samples : {len(labels_arr)}")
    print(f"   Feature shape : {feature_all.shape}")
    print(f"   Labels saved  : {feat_path}")
    print(f"   Features saved: {label_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract audio features for emotion classification')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Root directory containing actor sub-folders with .wav files')
    parser.add_argument('--no_augment', action='store_true',
                        help='Disable data augmentation')
    args = parser.parse_args()

    main(args.data_dir, augment=not args.no_augment)
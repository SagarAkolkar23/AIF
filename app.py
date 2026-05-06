

import os, pickle, tempfile
import librosa, numpy as np
import torch, torch.nn as nn
from flask import Flask, jsonify, request
from flask_cors import CORS

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
SCALER_PATH = os.path.join(BASE_DIR, 'model', 'scaler.pkl')
MODEL1_PATH = os.path.join(BASE_DIR, 'model_relu.pth')
MODEL2_PATH = os.path.join(BASE_DIR, 'model_tanh.pth')
MODEL3_PATH = os.path.join(BASE_DIR, 'model_xgb.pkl')

EMOTIONS  = ['neutral','calm','happy','sad','angry','fearful','disgust','surprised']
EMOJI_MAP = {'neutral':'😐','calm':'😌','happy':'😄','sad':'😢',
             'angry':'😠','fearful':'😨','disgust':'🤢','surprised':'😲'}
N_MFCC, FIXED_SR, NUM_CLASSES = 40, 22050, 8

# Accuracy weights from last training run - update if you retrain
ACC1, ACC2, ACC3 = 74.0, 66.0, 57.0
TOTAL_W = ACC1 + ACC2 + ACC3

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

with open(SCALER_PATH, 'rb') as f:
    scaler = pickle.load(f)
expected_features = scaler.n_features_in_
input_size = expected_features

def build_relu_model():
    return nn.Sequential(
        nn.Linear(input_size,512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(512,256),        nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(256,128),        nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(128,64),         nn.ReLU(),
        nn.Linear(64,NUM_CLASSES))

def build_tanh_model():
    return nn.Sequential(
        nn.Linear(input_size,512), nn.BatchNorm1d(512), nn.Tanh(), nn.Dropout(0.3),
        nn.Linear(512,256),        nn.BatchNorm1d(256), nn.Tanh(), nn.Dropout(0.3),
        nn.Linear(256,128),        nn.BatchNorm1d(128), nn.Tanh(), nn.Dropout(0.2),
        nn.Linear(128,64),         nn.Tanh(),
        nn.Linear(64,NUM_CLASSES))

model1 = build_relu_model()
model1.load_state_dict(torch.load(MODEL1_PATH, map_location=device))
model1.to(device).eval()

model2 = build_tanh_model()
model2.load_state_dict(torch.load(MODEL2_PATH, map_location=device))
model2.to(device).eval()

with open(MODEL3_PATH, 'rb') as f:
    model3 = pickle.load(f)

print(f"Models loaded | features={expected_features} | device={device}")

def mean_only(x): return np.mean(x, axis=1)
def mean_std(x):  return np.hstack([np.mean(x, axis=1), np.std(x, axis=1)])

def extract_features(path):
    audio, sr = librosa.load(path, sr=FIXED_SR)
    stft      = np.abs(librosa.stft(audio))
    harmonic  = librosa.effects.harmonic(audio)
    mfcc      = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    chroma    = librosa.feature.chroma_stft(S=stft, sr=sr)
    mel       = librosa.feature.melspectrogram(y=audio, sr=sr)
    contrast  = librosa.feature.spectral_contrast(S=stft, sr=sr)
    tonnetz   = librosa.feature.tonnetz(y=harmonic, sr=sr)
    zcr       = librosa.feature.zero_crossing_rate(audio)
    rms       = librosa.feature.rms(y=audio)
    if expected_features == 193:
        return np.hstack([mean_only(mfcc), mean_only(chroma), mean_only(mel),
                          mean_only(contrast), mean_only(tonnetz)])
    return np.hstack([mean_std(mfcc), mean_std(chroma), mean_std(mel),
                      mean_std(contrast), mean_std(tonnetz), mean_std(zcr), mean_std(rms)])

def get_probs(model, feat):
    with torch.no_grad():
        x = torch.tensor(feat, dtype=torch.float32).to(device)
        return torch.softmax(model(x), dim=1).cpu().numpy()

app = Flask(__name__)
CORS(app)
ALLOWED = {'wav','mp3','ogg','flac','m4a','webm'}

@app.route('/health')
def health():
    return jsonify({'status':'ok','feature_dim':expected_features,'device':str(device)})

@app.route('/predict', methods=['POST'])
def predict():
    if 'audio' not in request.files:
        return jsonify({'error':'No audio file. Send multipart/form-data with field "audio".'}), 400
    file = request.files['audio']
    if not file.filename:
        return jsonify({'error':'Empty filename.'}), 400
    ext = file.filename.rsplit('.',1)[-1].lower()
    if ext not in ALLOWED:
        return jsonify({'error':f'Unsupported format. Allowed: {ALLOWED}'}), 400

    with tempfile.NamedTemporaryFile(suffix='.'+ext, delete=False) as tmp:
        file.save(tmp.name); tmp_path = tmp.name

    try:
        feat   = scaler.transform([extract_features(tmp_path)])
        p1, p2 = get_probs(model1, feat), get_probs(model2, feat)
        p3     = model3.predict_proba(feat)
        ens    = (ACC1/TOTAL_W)*p1 + (ACC2/TOTAL_W)*p2 + (ACC3/TOTAL_W)*p3
        idx    = int(np.argmax(ens[0]))
        return jsonify({
            'emotion':    EMOTIONS[idx],
            'emoji':      EMOJI_MAP[EMOTIONS[idx]],
            'confidence': round(float(ens[0][idx])*100, 2),
            'all':        {EMOTIONS[i]: round(float(ens[0][i])*100, 2) for i in range(NUM_CLASSES)},
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        os.unlink(tmp_path)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
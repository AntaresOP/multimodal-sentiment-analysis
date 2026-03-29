import numpy as np
import librosa
from tensorflow.keras.models import load_model

# =========================================================
# Emotion labels (MUST match LabelEncoder training order)
# =========================================================
EMOTIONS = [
    "neutral",
    "fear",
    "angry",
    "happy",
    "disgust",
    "surprise",
    "sad"
]

# =========================================================
# Load trained CNN model
# =========================================================
MODEL_PATH = "model_weights/audio_sentiment/audio_cnn_emotion.h5"

model = load_model(MODEL_PATH, compile=False)

# Compile ONLY for evaluation / prediction safety
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# =========================================================
# MFCC extraction (matches training pipeline exactly)
# =========================================================
def extract_mfcc(file_path, max_len=173):
    try:
        audio, sr = librosa.load(
            file_path,
            sr=16000,
            duration=5.0
        )

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=40
        )  # (40, time)

        mfcc = mfcc.T  # (time, 40)

        # Pad / truncate TIME axis
        if mfcc.shape[0] < max_len:
            pad_width = max_len - mfcc.shape[0]
            mfcc = np.pad(mfcc, ((0, pad_width), (0, 0)))
        else:
            mfcc = mfcc[:max_len, :]

        mfcc = mfcc[..., np.newaxis]  # (173, 40, 1)
        return mfcc

    except Exception as e:
        print("❌ Audio preprocessing failed:", e)
        return None

# =========================================================
# Prediction function (used by Streamlit)
# =========================================================
def predict_audio_emotion(file_path):
    mfcc = extract_mfcc(file_path)

    if mfcc is None:
        return "unknown", 0.0

    mfcc = np.expand_dims(mfcc, axis=0)  # (1, 173, 40, 1)

    preds = model.predict(mfcc, verbose=0)[0]  # shape: (7,)

    emotion_index = int(np.argmax(preds))
    emotion = EMOTIONS[emotion_index]

    confidence = float(preds[emotion_index])  # 🔥 THIS IS THE CONFIDENCE

    return emotion, confidence

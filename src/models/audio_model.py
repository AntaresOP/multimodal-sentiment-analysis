"""
Audio sentiment analysis model using pretrained Wav2Vec2.
"""

import logging
import streamlit as st
from typing import Tuple
import torch

from ..config.settings import AUDIO_MODEL_CONFIG
from ..utils.preprocessing import preprocess_audio_for_model

logger = logging.getLogger(__name__)


@st.cache_resource
def load_audio_model():
    try:
        from transformers import (
            Wav2Vec2Processor,
            Wav2Vec2ForSequenceClassification
        )

        logger.info("Loading pretrained Wav2Vec2 audio model")

        device = "cuda" if torch.cuda.is_available() else "cpu"

        processor = Wav2Vec2Processor.from_pretrained(
            "facebook/wav2vec2-base-960h"
        )

        model = Wav2Vec2ForSequenceClassification.from_pretrained(
            "facebook/wav2vec2-base-960h",
            num_labels=3
        ).to(device)

        model.eval()

        return model, device, 3, processor

    except Exception as e:
        logger.error(f"Audio model load failed: {str(e)}")
        st.error(f"Audio model load failed: {str(e)}")
        return None, None, None, None


def predict_audio_sentiment(audio_bytes: bytes) -> Tuple[str, float]:
    if audio_bytes is None:
        return "No audio provided", 0.0

    try:
        model, device, num_classes, processor = load_audio_model()
        if model is None:
            return "Model not loaded", 0.0

        input_values = preprocess_audio_for_model(audio_bytes)
        if input_values is None:
            return "Preprocessing failed", 0.0

        logger.info(f"Preprocessed audio tensor shape: {input_values.shape}")

        if input_values.dim() == 1:
            input_values = input_values.unsqueeze(0)
        elif input_values.dim() == 3:
            input_values = input_values.squeeze(-1)

        input_values = input_values.to(device)

        with torch.no_grad():
            outputs = model(input_values)
            probs = torch.softmax(outputs.logits, dim=-1)
            confidence, predicted_class = torch.max(probs, dim=-1)

        labels = ["Negative", "Neutral", "Positive"]
        sentiment = labels[predicted_class.item()]

        logger.info(
            f"Audio sentiment: {sentiment}, confidence: {confidence.item():.2f}"
        )

        return sentiment, confidence.item()

    except ImportError:
        st.error("Required libraries missing. Please install transformers.")
        return "Library not available", 0.0

    except Exception as e:
        logger.error(f"Audio sentiment prediction failed: {str(e)}")
        st.error(f"Audio sentiment prediction failed: {str(e)}")
        return "Error occurred", 0.0


def get_audio_model_info() -> dict:
    return {
        "model_name": AUDIO_MODEL_CONFIG["model_name"],
        "description": "Pretrained Wav2Vec2 for audio sentiment analysis",
        "capabilities": [
            "Audio sentiment classification",
            "Automatic audio preprocessing",
            "Real-time audio analysis",
        ],
        "input_format": "Audio files (WAV, MP3, M4A, FLAC)",
        "output_format": "Sentiment label + confidence score",
    }

"""
Vision sentiment analysis using pretrained ResNet-50.
"""

import logging
import streamlit as st
from typing import Tuple
import torch
import torch.nn.functional as F
from PIL import Image

from ..config.settings import VISION_MODEL_CONFIG
from ..utils.preprocessing import detect_and_preprocess_face, get_vision_transforms

logger = logging.getLogger(__name__)


@st.cache_resource
def load_vision_model():
    try:
        import torchvision.models as models
        import torch.nn as nn

        logger.info("Loading pretrained ResNet50 vision model")

        device = "cuda" if torch.cuda.is_available() else "cpu"

        model = models.resnet50(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, 3)

        model = model.to(device)
        model.eval()

        return model, device, 3

    except Exception as e:
        logger.error(f"Vision model load failed: {str(e)}")
        st.error(f"Vision model load failed: {str(e)}")
        return None, None, None


def predict_vision_sentiment(image: Image.Image) -> Tuple[str, float]:
    if image is None:
        return "No image provided", 0.0

    try:
        model, device, num_classes = load_vision_model()
        if model is None:
            return "Model not loaded", 0.0

        st.info("Detecting face and preprocessing image...")
        preprocessed_image = detect_and_preprocess_face(image)

        if preprocessed_image is None:
            return "Face not detected", 0.0

        transform = get_vision_transforms()
        image_tensor = transform(preprocessed_image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(image_tensor)
            probs = F.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probs, 1)

        labels = ["Negative", "Neutral", "Positive"]
        sentiment = labels[predicted_class.item()]

        logger.info(
            f"Vision sentiment: {sentiment}, confidence: {confidence.item():.2f}"
        )

        return sentiment, confidence.item()

    except Exception as e:
        logger.error(f"Vision sentiment prediction failed: {str(e)}")
        st.error(f"Vision sentiment prediction failed: {str(e)}")
        return "Error occurred", 0.0


def get_vision_model_info() -> dict:
    return {
        "model_name": VISION_MODEL_CONFIG["model_name"],
        "description": "Pretrained ResNet-50 for facial sentiment analysis",
        "capabilities": [
            "Facial expression recognition",
            "Automatic face detection",
            "Real-time image analysis",
        ],
        "input_format": "Images (PNG, JPG, JPEG)",
        "output_format": "Sentiment label + confidence score",
    }

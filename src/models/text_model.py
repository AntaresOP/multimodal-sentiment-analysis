import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

# -------------------------
# Resolve project root
# -------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEXT_MODEL_PATH = PROJECT_ROOT / "model_weights" / "text_sentiment"

# -------------------------
# Safety check
# -------------------------
if not TEXT_MODEL_PATH.exists():
    raise FileNotFoundError(f"Text model folder not found at: {TEXT_MODEL_PATH}")

# -------------------------
# Load tokenizer & model (LOCAL ONLY)
# -------------------------
tokenizer = AutoTokenizer.from_pretrained(
    str(TEXT_MODEL_PATH),
    use_fast=False,
    local_files_only=True
)

model = AutoModelForSequenceClassification.from_pretrained(
    str(TEXT_MODEL_PATH),
    local_files_only=True
)
model.eval()

# -------------------------
# Label mapping (VERY IMPORTANT)
# -------------------------
LABEL_MAP = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

# -------------------------
# Prediction function
# -------------------------
def predict_text_sentiment(text: str):
    if not text or not text.strip():
        return "Unknown", "0.00"

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=1)

    confidence, predicted_class = torch.max(probs, dim=1)

    sentiment_label = LABEL_MAP.get(predicted_class.item(), "Unknown")
    confidence_score = round(confidence.item(), 4)

    return sentiment_label, str(confidence_score)

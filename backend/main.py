import json
from functools import lru_cache
from pathlib import Path

import joblib
import tensorflow as tf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from tensorflow.keras import layers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELS_DIR = Path(__file__).parent / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Model registry. The order here is the order in the frontend dropdown.
#   kind = sklearn -> single .pkl pipeline (TF-IDF + classifier)
#   kind = keras   -> TextVectorization vocab + config + *_core.keras
#   kind = hf      -> HuggingFace folder saved with save_pretrained()
# ---------------------------------------------------------------------------
MODELS = {
    "logistic": {
        "title": "TF-IDF + Logistic Regression",
        "description": "TF-IDF baseline · English headlines",
        "kind": "sklearn",
        "file": "tfidf_logistic_regression.pkl",
    },
    "svm": {
        "title": "TF-IDF + Linear SVM",
        "description": "TF-IDF n-grams · English headlines",
        "kind": "sklearn",
        "file": "tfidf_linear_svm.pkl",
    },
    "mlp": {
        "title": "Embedding + MLP",
        "description": "Learned word embeddings · English headlines",
        "kind": "keras",
        "subdir": "embedding_mlp",
        "prefix": "embedding_mlp",
    },
    "bilstm": {
        "title": "BiLSTM",
        "description": "Bidirectional LSTM · English headlines",
        "kind": "keras",
        "subdir": "bilstm",
        "prefix": "bilstm",
    },
    "roberta_news": {
        "title": "RoBERTa · News",
        "description": "Fine-tuned on news headlines · English",
        "kind": "hf",
        "dir": "roberta_news",
        "max_length": 64,
    },
    "roberta_reddit": {
        "title": "RoBERTa · Reddit",
        "description": "Fine-tuned on Reddit comments · English",
        "kind": "hf",
        "dir": "roberta_reddit",
        "max_length": 128,
    },
    "roberta_twitter": {
        "title": "RoBERTa · Twitter",
        "description": "Fine-tuned on tweets · English (experimental, weak)",
        "kind": "hf",
        "dir": "roberta_twitter",
        "max_length": 128,
    },
    "xlm_roberta_mixed": {
        "title": "XLM-RoBERTa · Mixed (EN / RU / KK)",
        "description": "News + Reddit · English, Russian, Kazakh",
        "kind": "hf",
        "dir": "xlm_roberta_mixed",
        "max_length": 128,
    },
    "xlm_roberta_tuned": {
        "title": "XLM-RoBERTa · Tuned (EN / RU / KK)",
        "description": "Hyperparameter-tuned · higher precision, weaker on Kazakh",
        "kind": "hf",
        "dir": "best_checkpoint",
        "max_length": 128,
    },
}


def find_file(subdir, name):
    """Look in models/<subdir>/<name> first, then models/<name> (flat layout)."""
    for candidate in (MODELS_DIR / subdir / name, MODELS_DIR / name):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{subdir}/{name}")


def is_available(spec):
    try:
        if spec["kind"] == "sklearn":
            return (MODELS_DIR / spec["file"]).exists()
        if spec["kind"] == "keras":
            find_file(spec["subdir"], f"{spec['prefix']}_core.keras")
            return True
        if spec["kind"] == "hf":
            return (MODELS_DIR / spec["dir"] / "config.json").exists()
    except FileNotFoundError:
        return False
    return False


# ---------------------------------------------------------------------------
# Loaders (lazy: a model is loaded on first request and then cached)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def load_sklearn(model_id):
    return joblib.load(MODELS_DIR / MODELS[model_id]["file"])


@lru_cache(maxsize=None)
def load_keras(model_id):
    spec = MODELS[model_id]
    sub, prefix = spec["subdir"], spec["prefix"]

    with open(find_file(sub, f"{prefix}_vocabulary.json"), encoding="utf-8") as f:
        vocabulary = json.load(f)
    with open(find_file(sub, f"{prefix}_config.json"), encoding="utf-8") as f:
        config = json.load(f)

    vectorizer = layers.TextVectorization(
        max_tokens=config["max_tokens"],
        output_mode="int",
        output_sequence_length=config["sequence_length"],
        vocabulary=vocabulary,
    )
    core = tf.keras.models.load_model(find_file(sub, f"{prefix}_core.keras"))
    return vectorizer, core, config.get("threshold", 0.5)


@lru_cache(maxsize=None)
def load_hf(model_id):
    path = MODELS_DIR / MODELS[model_id]["dir"]
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


# ---------------------------------------------------------------------------
# Predictors: each returns (pred, confidence, score_type)
# ---------------------------------------------------------------------------
def predict_sklearn(model_id, text):
    model = load_sklearn(model_id)
    pred = int(model.predict([text])[0])

    if hasattr(model, "predict_proba"):
        confidence = float(model.predict_proba([text])[0][pred])
        score_type = "probability"
    else:
        confidence = abs(float(model.decision_function([text])[0]))
        score_type = "margin"

    return pred, confidence, score_type


def predict_keras(model_id, text):
    vectorizer, core, threshold = load_keras(model_id)
    token_ids = vectorizer(tf.constant([text]))
    prob = float(core(token_ids, training=False).numpy()[0][0])

    pred = int(prob >= threshold)
    confidence = prob if pred == 1 else 1 - prob
    return pred, confidence, "probability"


def predict_hf(model_id, text):
    tokenizer, model = load_hf(model_id)
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MODELS[model_id]["max_length"],
    ).to(DEVICE)

    with torch.inference_mode():
        logits = model(**inputs).logits

    probs = torch.softmax(logits, dim=1)[0]
    pred = int(torch.argmax(probs).item())
    return pred, float(probs[pred].item()), "probability"


PREDICTORS = {
    "sklearn": predict_sklearn,
    "keras": predict_keras,
    "hf": predict_hf,
}


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
app = FastAPI(title="Sarcasm Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str
    model: str


@app.get("/models")
def list_models():
    # Only models whose files are really on disk are offered to the frontend.
    return [
        {"id": key, "title": spec["title"], "description": spec["description"]}
        for key, spec in MODELS.items()
        if is_available(spec)
    ]


@app.post("/predict")
def predict(req: PredictRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is empty")

    spec = MODELS.get(req.model)
    if spec is None:
        raise HTTPException(status_code=404, detail="Unknown model")
    if not is_available(spec):
        raise HTTPException(status_code=503, detail="Model files not found on the server")

    pred, confidence, score_type = PREDICTORS[spec["kind"]](req.model, text)

    return {
        "model": req.model,
        "label": pred,
        "result": "Sarcastic" if pred == 1 else "Not sarcastic",
        "confidence": round(confidence, 3),
        "score_type": score_type,
    }
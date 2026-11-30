# Sarcasm Detector

A web application that decides whether a short text is **sarcastic** or **not sarcastic**. It works in **English, Russian and Kazakh**, offers nine trained models, and shows the verdict with a red-panda mascot: friendly for plain text, angry for sarcasm.

- **Frontend:** React, pixel-art interface (violet palette, Jersey 10 font)
- **Backend:** FastAPI, serves every model through a small JSON API
- **Models:** from TF-IDF baselines to multilingual XLM-RoBERTa
- **Languages:** English, Russian, Kazakh (multilingual model)

> Research notebooks, experiments and additional information are in the research repository:
> **https://github.com/timsun8/NLP-Project**

---

## How it works

1. The frontend loads the list of available models from `GET /api/models`.
2. The user chooses a model, types up to 400 characters and presses **CHECK**.
3. The frontend sends `POST /api/predict` with `{text, model}`.
4. The backend loads the model on first use (then keeps it in memory), predicts, and returns the label and confidence.
5. A result window opens with the verdict and the matching mascot.

## Models

| API id | Model | Trained on |
|---|---|---|
| `logistic` | TF-IDF + Logistic Regression | News headlines |
| `svm` | TF-IDF + Linear SVM | News headlines |
| `mlp` | Embedding + MLP | News headlines |
| `bilstm` | BiLSTM | News headlines |
| `roberta_news` | RoBERTa · News | News headlines |
| `roberta_reddit` | RoBERTa · Reddit | Reddit comments |
| `roberta_twitter` | RoBERTa · Twitter (experimental, weak) | Tweets |
| `xlm_roberta_mixed` | **XLM-RoBERTa · Mixed (EN / RU / KK)**, final model | News + Reddit, EN/RU/KK |
| `xlm_roberta_tuned` | XLM-RoBERTa · Tuned (EN / RU / KK), experimental | News + Reddit, EN/RU/KK |

Only models whose files exist in `backend/models/` are offered to the frontend.

## Results

| Experiment | Test F1 |
|---|---|
| TF-IDF + Logistic Regression (News) | 0.8392 |
| TF-IDF + Linear SVM (News) | 0.8455 |
| Embedding + MLP (News) | 0.8388 |
| BiLSTM (News) | 0.8634 |
| RoBERTa (News, in-domain) | **0.9256** |
| RoBERTa trained on News, tested on Reddit | 0.0891 |
| RoBERTa (Reddit, comment only) | 0.7298 |
| **XLM-RoBERTa, News + Reddit, EN / RU / KK** | **0.7643** |

Key observations:

- RoBERTa is clearly the best architecture on News, but a News-trained model fails on Reddit, so performance is strongly domain-dependent.
- The multilingual model is strongest on English and weakest on Kazakh. Russian and Kazakh test sets are machine translations, so these numbers are not a benchmark of natural sarcasm in those languages.
- Twitter data were too small and imbalanced to be included in the final model.

### Hyperparameter tuning

A grid search (learning rate 1e-5 / 2e-5 / 3e-5 × weight decay 0.0 / 0.01 / 0.05, seven configurations, early pruning) was run for XLM-RoBERTa. The best configuration (learning rate 1e-5, weight decay 0.0) raised validation F1 from about 0.7619 to 0.7681.

| Test metric | Original | Tuned |
|---|---|---|
| Accuracy | 0.7715 | **0.7747** |
| Precision | 0.7695 | **0.7820** |
| Recall | **0.7593** | 0.7465 |
| F1 | **0.7644** | 0.7638 |
| MCC | 0.5426 | **0.5492** |
| ROC-AUC | 0.8586 | **0.8636** |
| PR-AUC | 0.8611 | **0.8672** |

Tuning improved precision and the threshold-independent metrics but not F1, and it hurt Kazakh Reddit (F1 0.6617 → 0.6341). The **original model stays the final one**; the tuned checkpoint is available in the app as an experimental model. Further gains are expected mainly from better data and preprocessing rather than more model tuning.

## Project structure

```
.
├── backend/
│   ├── main.py                      # FastAPI app and model registry
│   └── models/                      # trained model files (not included, see below)
│       ├── tfidf_logistic_regression.pkl
│       ├── tfidf_linear_svm.pkl
│       ├── embedding_mlp/           # *_vocabulary.json, *_config.json, *_core.keras
│       ├── bilstm/
│       ├── roberta_news/            # HuggingFace folders (save_pretrained)
│       ├── roberta_reddit/
│       ├── roberta_twitter/
│       ├── xlm_roberta_mixed/
│       └── best_checkpoint/         # tuned XLM-RoBERTa (served as xlm_roberta_tuned)
├── frontend/
│   ├── src/App.jsx                  # whole React application
│   └── public/                      # logo, background pattern, panda sprites
├── project1.ipynb                   # data preparation, training, model comparison
├── tuning.ipynb                     # XLM-RoBERTa hyperparameter search
└── README.md
```

## Getting started

### 1. Backend

```bash
cd backend
pip install fastapi uvicorn joblib scikit-learn tensorflow torch transformers
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive API docs: <http://localhost:8000/docs>

Trained model files are large and are not stored in the repository. Run the notebooks to produce them, or copy existing ones into `backend/models/` following the layout above. Models whose files are missing are simply not shown in the app. A GPU is used automatically if available.

### 2. Frontend

Put `App.jsx` into the `src/` folder of a React project (for example created with Vite) and the PNG files into `public/`. The frontend calls `/api/models` and `/api/predict`, while the backend routes are `/models` and `/predict`, so the dev server must forward `/api` to the backend and remove the prefix. With Vite:

```js
// vite.config.js
export default {
  server: {
    proxy: {
      "/api": {
        target: "http://localhost:8000",
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
};
```

Then install the dependencies and start the dev server:

```bash
cd frontend
npm install
npm run dev
```

Open the address printed in the terminal (with Vite, usually <http://localhost:5173>). The backend must be running on port 8000 at the same time.

If the model list is empty ("No models loaded"), check that the backend is running, that the proxy rule exists, and that `backend/models/` is not empty.

## API

### `GET /models`

Returns the available models.

```json
[
  { "id": "xlm_roberta_mixed",
    "title": "XLM-RoBERTa · Mixed (EN / RU / KK)",
    "description": "News + Reddit · English, Russian, Kazakh" }
]
```

### `POST /predict`

```json
// request
{ "text": "Oh great, another meeting that could have been an email.",
  "model": "xlm_roberta_mixed" }

// response
{ "model": "xlm_roberta_mixed",
  "label": 1,
  "result": "Sarcastic",
  "confidence": 0.912,
  "score_type": "probability" }
```

`score_type` is `"margin"` for the SVM, which has no probability output, so its value cannot be compared with the other models.

| Status | Meaning |
|---|---|
| 400 | Text is empty |
| 404 | Unknown model id |
| 503 | Model is known but its files are not on the server |
| 422 | Malformed request body |

## Data and methodology

- **News Headlines:** 28,503 headlines after removing duplicates, split 80 / 10 / 10 with a stratified split.
- **Reddit:** 30,000 balanced comments sampled from more than a million.
- **Twitter:** small, imbalanced dataset (explored, excluded from the final model).
- **Multilingual set:** News + Reddit translated to Russian and Kazakh with `facebook/nllb-200-distilled-600M`. Data are split before translation and a check ensures no source example appears in more than one split. No translation is done at inference time.
- **Metrics:** Accuracy, Precision, Recall and F1 of the sarcastic class; MCC, ROC-AUC, PR-AUC and confusion matrices in the tuning study.

## Limitations

- Sarcasm depends on context, tone and culture, and Reddit is noisy and informal.
- Russian and Kazakh training and test data are machine translations, so reported scores do not measure performance on naturally written sarcasm in those languages.
- Cross-domain and cross-language performance is uneven; the aggregate F1 hides easy (News, English) and hard (Reddit, Kazakh) subsets.
- CORS is open to all origins for development; restrict it before any public deployment.

## Research repository

The research work behind this project (experiments, notebooks and additional information) lives in a separate repository:

**https://github.com/timsun8/NLP-Project**

## Authors

Nurlanov Timur, Zhorabek Beknur. Course: Introduction to Natural Language Processing.
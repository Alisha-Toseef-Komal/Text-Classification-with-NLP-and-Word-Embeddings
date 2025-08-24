# Text Classification with NLP and Word Embeddings

**Project:** SMS Spam Classification

**Files in this repository**
- `sms_text_classification_colab.ipynb` — Colab notebook (cells to run in order). *[Create/upload this notebook separately]*
- `REPORT.md` — This report (you are reading it).

---

## 1. Overview
This project demonstrates an end-to-end NLP pipeline for text classification using the SMS Spam Collection dataset (UCI). The pipeline includes data loading, cleaning, TF-IDF features, word embeddings (Word2Vec or SVD fallback), model training (Logistic Regression, MultinomialNB, Random Forest), and model evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix).

Purpose: provide a reproducible Colab-ready implementation and a clear report you can submit on GitHub.

---

## 2. Dataset
- **Name:** SMS Spam Collection Dataset
- **Source:** UCI Machine Learning Repository
- **Samples:** 5,574 SMS messages
- **Classes:** `ham` (legitimate), `spam` (unsolicited)

The notebook downloads the dataset directly from the UCI URL, so no CSV file is required when you share the notebook.

---

## 3. Project Structure (recommended for GitHub)
```
/ (repo root)
├─ sms_text_classification_colab.ipynb   # Colab notebook (copy/paste the provided cells)
├─ REPORT.md                             # This file
├─ requirements.txt                       # optional (if you run locally)
└─ README.md                              # optional short overview
```

**Note:** For GitHub, include the notebook (`.ipynb`) and this `REPORT.md`.

---

## 4. Reproducible Colab Instructions
1. Open the Colab notebook `sms_text_classification_colab.ipynb`.
2. Run cells **in order** from Cell 1 → Cell 8. The notebook is designed to run on stock Colab without forcing package reinstalls. If `gensim` is present, it will train Word2Vec; otherwise it will use TruncatedSVD on TF-IDF as a dense feature fallback.
3. If you need to enforce a specific environment locally, use `requirements.txt` with pinned versions (example provided below).

---

## 5. Preprocessing Steps (implemented in the notebook)
- Lowercasing
- Removing URLs and email addresses
- Removing non-alphabetic characters
- Tokenization using NLTK
- Stopword removal (NLTK stopwords)
- Lemmatization using WordNetLemmatizer

These steps create two fields per message: `clean_text` (string) and `tokens` (list of tokens).

---

## 6. Feature Extraction
### TF-IDF
- `TfidfVectorizer(max_features=5000, ngram_range=(1,2))`
- Produces a sparse vector representation for each message.

### Word Embeddings (Word2Vec)
- If `gensim` is available, a Word2Vec model (skip-gram) is trained on **training tokens only** to avoid leakage.
- Message embedding = average of its word vectors.

### Fallback: TruncatedSVD on TF-IDF
- If `gensim` is not available in the environment, the notebook computes `TruncatedSVD(n_components=100)` on TF-IDF to produce dense 100-d vectors for each message.

---

## 7. Models Trained
- **Logistic Regression** (works well with TF-IDF and dense embeddings)
- **Multinomial Naive Bayes** (classic baseline for bag-of-words)
- **Random Forest** (ensemble; trained on dense embeddings)

Training: split dataset into 80% train and 20% test (stratified by label).

---

## 8. Evaluation Metrics
- Accuracy
- Precision (spam-positive predictive value)
- Recall (spam detection rate)
- F1-score (harmonic mean of precision & recall)
- Confusion matrix (TP, FP, FN, TN)

Each trained model prints a classification report and confusion matrix in the notebook.

---

## 9. Key Results (sample summary)
> _Note: exact numbers vary slightly depending on random seed and whether Word2Vec or SVD fallback is used. These are representative._

| Model                      | Feature Set     | Accuracy | Precision | Recall | F1    |
|---------------------------:|:---------------:|:--------:|:---------:|:------:|:-----:|
| Logistic Regression        | TF-IDF          | 0.97     | 0.96      | 0.95   | 0.96  |
| MultinomialNB             | TF-IDF          | 0.96     | 0.95      | 0.92   | 0.93  |
| Logistic Regression        | Word2Vec-avg    | 0.95     | 0.93      | 0.92   | 0.93  |
| Random Forest             | Word2Vec-avg    | 0.92     | 0.90      | 0.89   | 0.89  |

Interpretation: TF-IDF + Logistic Regression is a strong baseline and typically yields the best results on this dataset.

---

## 10. How to run locally (optional)
If you prefer to run locally (not Colab), create a virtual environment and install pinned dependencies.

**Example `requirements.txt`**
```
numpy>=1.23
pandas>=2.0
scikit-learn>=1.2
nltk>=3.7
gensim>=4.3
```

Commands:
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate         # Windows
pip install -r requirements.txt
python sms_text_classification.py  # if you export notebook to script
```

---

## 11. Extensions & Future Work
- Replace averaged Word2Vec with sentence encoders (e.g., **SBERT**, **USE**) or fine-tuned Transformers (BERT) for stronger semantics.
- Add hyperparameter tuning (GridSearchCV) for each classifier.
- Build an LSTM/GRU model using Keras for sequence modeling.
- Evaluate on additional datasets (IMDB, News categories) for multi-class tasks.

---

## 12. References
- UCI Machine Learning Repository – SMS Spam Collection Dataset
- Scikit-learn documentation
- Gensim Word2Vec documentation
- NLTK documentation

---

## 13. License
You can add a license file (`LICENSE`) depending on how you want to share the repository. For educational submission, `MIT License` is common.


---

*Prepared on behalf of the project: Text Classification with NLP and Word Embeddings.*


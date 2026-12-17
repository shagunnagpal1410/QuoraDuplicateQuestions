# Quora Question Pairs: Duplicate Question Detection

Predicts whether two Quora questions ask the same thing, using the [Quora Question Pairs](https://www.kaggle.com/competitions/quora-question-pairs) data (404,290 pairs).

## Approach

1. Clean the text (symbols, numbers, contractions, HTML, punctuation).
2. Build 22 features: basic counts, token overlap, length and fuzzy matching.
3. Average 200-dimension Word2Vec vectors for each question.
4. Train on the 422 inputs with an 80/20 split (`random_state=2`).

## Results

| Model | Test accuracy | F1 (duplicates) |
|---|---|---|
| Baseline (always "not duplicate") | 63.25% | 0.00 |
| Logistic Regression | 73.81% | 0.62 |
| Neural network (final epoch) | 80.41% | not measured |
| **XGBoost** | **82.08%** | **0.76** |

## Setup

Accept the competition rules on Kaggle, then:

```bash
pip install kagglehub numpy pandas seaborn matplotlib beautifulsoup4 nltk distance fuzzywuzzy gensim scikit-learn xgboost tensorflow tqdm jupyter
jupyter notebook
```

XGBoost uses `device="cuda"`, which needs a GPU. Remove that argument to run on CPU. The data path is set for Google Colab; change it if you run elsewhere.

## Usage

After training, `predict(q1, q2)` uses the neural network and `predict2(q1, q2)` uses XGBoost. `1` means duplicate.

## Limitations

- Word order is weakly captured: "Delhi to Mumbai" and "Mumbai to Delhi" are predicted as duplicates.
- "Learn Python" and "learn Java" are also predicted as duplicates.
- Word2Vec is trained on all questions, including test ones, so scores may be optimistic.
- The neural network uses the test set as validation data.

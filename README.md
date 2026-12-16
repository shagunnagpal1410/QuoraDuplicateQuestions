# Quora Duplicate Question Pairs – NLP & Machine Learning

## Project Overview

This project aims to identify whether two questions on Quora are semantically similar or duplicates using Natural Language Processing (NLP) and Machine Learning techniques.

The model analyzes pairs of questions, extracts meaningful textual and numerical features, and predicts whether the questions have the same intent.

## Dataset

- **Dataset:** Quora Question Pairs
- **Source:** [Kaggle – Quora Question Pairs](https://www.kaggle.com/c/quora-question-pairs)
- **Target variable:** `is_duplicate`
  - `1` – Duplicate questions
  - `0` – Non-duplicate questions
- A sample of 30,000 records was used for model development.

## Technologies Used

- Python
- NumPy and Pandas
- Matplotlib and Seaborn
- NLTK
- Gensim
- Scikit-learn
- XGBoost
- FuzzyWuzzy
- Word2Vec

## Project Workflow

### 1. Data Exploration and Preprocessing
- Performed exploratory data analysis (EDA).
- Examined missing values, duplicate records, and class distribution.
- Cleaned and normalized questions by handling special characters, numbers, and text formatting.
- Applied text preprocessing to both questions.

### 2. Feature Engineering

Extracted several features to measure the similarity between question pairs:

- Number of words in each question.
- Number of common words.
- Total words and word-sharing ratio.
- Character lengths of questions.
- Stop-word-based similarity features.
- Absolute length difference and average length.
- Longest common substring ratio.
- Fuzzy matching features such as QRatio, Partial Ratio, Token Sort Ratio, and Token Set Ratio.

### 3. Word Embeddings

- Trained a custom Word2Vec model using Gensim.
- Generated 200-dimensional word embeddings.
- Represented each question using the average of its word vectors.
- Combined the resulting question embeddings with engineered numerical features.

### 4. Model Training

Trained and evaluated the following classification algorithms:

- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

Used an 80:20 train-test split for model evaluation.

## Results

| Model | Accuracy |
|---|---:|
| Logistic Regression | 72.80% |
| Random Forest | 77.47% |

The XGBoost model was also evaluated using a confusion matrix.

## How to Run the Project

1. Clone the repository:

   ```bash
   git clone https://github.com/shagunnagpal1410/QuoraDuplicateQuestions.git
   ```

2. Navigate to the project directory:

   ```bash
   cd QuoraDuplicateQuestions
   ```

3. Install the required libraries:

   ```bash
   pip install numpy pandas matplotlib seaborn nltk gensim scikit-learn xgboost fuzzywuzzy python-Levenshtein kagglehub
   ```

4. Open the Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

5. Open `quoraquestionpairs.ipynb` and execute the cells.

**Note:** The notebook downloads the dataset through KaggleHub. You need to configure Kaggle authentication and accept the competition's dataset terms before downloading it.

## Future Improvements

- Experiment with TF-IDF and other text representation techniques.
- Explore advanced sentence embeddings and transformer-based models.
- Tune model hyperparameters to improve classification performance.
- Experiment with deep learning architectures for semantic similarity detection.

---

**Author:** Shagun Nagpal

[GitHub Profile](https://github.com/shagunnagpal1410)

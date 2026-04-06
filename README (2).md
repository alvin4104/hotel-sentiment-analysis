# Sentiment Analysis of Hotel Reviews (TripAdvisor / Booking.com)

**Course:** Computer Linguistics — HUFLIT  
**Project Type:** Sentiment Analysis (Text Classification)  
**Data Source:** Hotel reviews from TripAdvisor / Booking.com  
**Labels:** POSITIVE / NEUTRAL / NEGATIVE  

---

## Project Overview

This project performs sentiment analysis on hotel reviews to classify guest experiences as **positive**, **neutral**, or **negative**. It compares three supervised machine learning classifiers against a VADER lexicon-based baseline using TF-IDF text features.

## Models Used

| Model | Type |
|-------|------|
| Naive Bayes | Machine Learning |
| Support Vector Machine (SVM) | Machine Learning |
| Logistic Regression | Machine Learning |
| VADER | Lexicon-Based Baseline |

## Pipeline

```
Raw Hotel Reviews
      ↓
Rating-based Sentiment Labelling (7-10: positive, 4-6: neutral, 1-3: negative)
      ↓
Text Preprocessing (lowercase, remove stop words, punctuation)
      ↓
TF-IDF Vectorization (max 5,000 features, unigrams + bigrams)
      ↓
80/20 Stratified Train/Test Split
      ↓
Model Training & Evaluation (Accuracy, Precision, Recall, F1)
      ↓
Visualization (Distribution, Accuracy, WordCloud, Confusion Matrix)
```

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/alvin4104/hotel-sentiment-analysis.git
cd hotel-sentiment-analysis

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
python main.py
```

## Output Files

| File | Description |
|------|-------------|
| `results.png` | Sentiment distribution, model accuracy, WordCloud |
| `confusion_matrix.png` | Confusion matrix of best model |

## Install Dependencies

```bash
pip install pandas numpy scikit-learn vaderSentiment wordcloud matplotlib seaborn
```

## Dataset

Using built-in sample data for demonstration.  
For full experiments, download: [TripAdvisor Hotel Reviews](https://www.kaggle.com/datasets/andrewmvd/trip-advisor-hotel-reviews)

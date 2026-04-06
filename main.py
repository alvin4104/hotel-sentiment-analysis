"""
Project: Sentiment Analysis of Hotel Reviews (TripAdvisor / Booking.com)
Dataset: Hotel reviews labelled as POSITIVE, NEUTRAL, or NEGATIVE
"""

import pandas as pd
import numpy as np
import re
import string
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ── 1. LOAD DATASET ──────────────────────────────────────────────────
# Recommended dataset: TripAdvisor Hotel Reviews (Kaggle)
# https://www.kaggle.com/datasets/andrewmvd/trip-advisor-hotel-reviews

sample_data = {
    'review': [
        "Absolutely stunning hotel! The room was spotless, staff incredibly friendly and helpful.",
        "Terrible experience. Room was dirty, no hot water, staff rude and unhelpful throughout.",
        "Decent place to stay. Nothing special but clean enough and location was convenient.",
        "Best hotel I have ever stayed in! Breakfast was amazing and the pool was gorgeous.",
        "Very disappointed. Noisy rooms, broken AC, and housekeeping never came. Avoid this place.",
        "Average hotel for the price. Bed was comfortable but bathroom needed renovation badly.",
        "Wonderful stay from start to finish! Staff went above and beyond to make us comfortable.",
        "Horrible! They lost our reservation and gave us a tiny dirty room as compensation.",
        "Pretty good overall. Check-in was smooth and the restaurant had decent food options.",
        "Exceptional service and beautiful decor. Will definitely book again on our next trip!",
        "Disgusting conditions. Found cockroaches in the bathroom and mold on the ceiling.",
        "It was okay, nothing memorable. The gym was small and the wifi was slow but stable.",
        "Outstanding hotel! Every detail was perfect, from the welcome drink to the late checkout.",
        "Worst hotel stay ever. Staff were dismissive, room smelled awful, elevator was broken.",
        "Reasonable value for money. Quiet location and comfortable beds but small bathroom.",
        "Fantastic! The concierge arranged everything perfectly and the view was breathtaking.",
        "Not worth the price at all. Overpriced for what you get, very mediocre service.",
        "Good enough for a one-night stay. Convenient location near the train station.",
        "Loved every moment! Spa was incredible, food was delicious, staff were so attentive.",
        "Shocking state of the rooms. Paint peeling, stained sheets, and a broken window lock.",
        "Fair hotel with some pros and cons. Breakfast was good but the pool was too crowded.",
        "Absolutely perfect in every way! This hotel exceeded all of our very high expectations.",
        "Very poor experience. Long wait at check-in and room was not ready until late evening.",
        "Satisfactory stay. The bar was well-stocked and the terrace had a pleasant atmosphere.",
        "Magnificent property! Impeccable cleanliness, warm hospitality, and stunning facilities.",
        "Dreadful stay. Overcharged on the bill and management refused to correct the mistake.",
        "Okay for the budget price range. Basic amenities, clean sheets, friendly front desk.",
        "Incredible hotel experience! From the moment we arrived we felt truly special and valued.",
        "Appalling service. Waited 45 minutes for room service that never actually arrived.",
        "Not bad at all. Comfortable stay, good breakfast buffet, central location in the city.",
    ],
    'rating': [
        9, 2, 6, 10, 1, 5, 9, 1, 7, 10,
        1, 5, 10, 1, 6, 9, 3, 6, 10, 1,
        5, 10, 2, 6, 10, 1, 5, 10, 2, 6
    ]
}

df = pd.DataFrame(sample_data)

def label_sentiment(rating):
    if rating >= 7:
        return 'positive'
    elif rating >= 4:
        return 'neutral'
    else:
        return 'negative'

df['sentiment'] = df['rating'].apply(label_sentiment)

print("=" * 60)
print("SENTIMENT ANALYSIS OF HOTEL REVIEWS")
print("(TripAdvisor / Booking.com)")
print("=" * 60)
print(f"\nDataset shape: {df.shape}")
print("\nSentiment Distribution:")
print(df['sentiment'].value_counts())

# ── 2. PREPROCESSING ─────────────────────────────────────────────────
STOP_WORDS = {
    'the','a','an','is','it','in','on','at','to','for','of','and',
    'or','but','this','that','was','are','be','have','has','had',
    'do','does','did','will','would','could','should','with','from',
    'by','about','as','its','were','been','their','they','we','i',
    'my','our','us','me','very','so','too','also','just','even',
    'hotel','room','stay','stayed','rooms','place','night','trip'
}

def preprocess(text):
    t = str(text).lower()
    t = re.sub(r'http\S+|www\S+', '', t)
    t = re.sub(r'\d+', '', t)
    t = t.translate(str.maketrans('', '', string.punctuation))
    tokens = [w for w in t.split()
              if w not in STOP_WORDS and len(w) > 2]
    return ' '.join(tokens)

df['clean_text'] = df['review'].apply(preprocess)
print("\nSample preprocessed:")
print(df[['review','clean_text']].head(3).to_string())

# ── 3. TRAIN/TEST SPLIT ───────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'], df['sentiment'],
    test_size=0.2, random_state=42, stratify=df['sentiment']
)
print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")

# ── 4. TF-IDF VECTORIZATION ───────────────────────────────────────────
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf  = vectorizer.transform(X_test)

# ── 5. TRAIN & EVALUATE ML MODELS ────────────────────────────────────
models = {
    'Naive Bayes':         MultinomialNB(),
    'SVM':                 LinearSVC(max_iter=2000),
    'Logistic Regression': LogisticRegression(max_iter=300)
}

results = {}
print("\n" + "=" * 60)
print("MODEL PERFORMANCE RESULTS")
print("=" * 60)

for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    pred = model.predict(X_test_tfidf)
    acc  = accuracy_score(y_test, pred)
    results[name] = {'accuracy': acc, 'pred': pred}
    print(f"\n── {name} ── Accuracy: {acc:.3f}")
    print(classification_report(y_test, pred, zero_division=0))

# ── 6. VADER BASELINE ─────────────────────────────────────────────────
sia = SentimentIntensityAnalyzer()

def vader_label(text):
    score = sia.polarity_scores(str(text))['compound']
    if score >= 0.05:   return 'positive'
    elif score <= -0.05: return 'negative'
    else:               return 'neutral'

vader_preds = df['review'].iloc[y_test.index].apply(vader_label)
vader_acc   = accuracy_score(y_test, vader_preds)
results['VADER (Lexicon)'] = {'accuracy': vader_acc, 'pred': vader_preds}
print(f"\n── VADER Lexicon ── Accuracy: {vader_acc:.3f}")
print(classification_report(y_test, vader_preds, zero_division=0))

# ── 7. VISUALIZATIONS ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Sentiment Analysis of Hotel Reviews (TripAdvisor / Booking.com)',
             fontsize=13, fontweight='bold')

# 7.1 Sentiment Distribution
sentiment_counts = df['sentiment'].value_counts()
colors = ['#2ecc71', '#e74c3c', '#f39c12']
axes[0].bar(sentiment_counts.index, sentiment_counts.values, color=colors, width=0.5)
axes[0].set_title('Sentiment Distribution', fontweight='bold')
axes[0].set_xlabel('Sentiment')
axes[0].set_ylabel('Count')
for i, v in enumerate(sentiment_counts.values):
    axes[0].text(i, v + 0.1, f'{v} ({v/len(df)*100:.0f}%)',
                 ha='center', fontweight='bold')

# 7.2 Model Accuracy
model_names  = list(results.keys())
model_scores = [results[m]['accuracy'] for m in model_names]
bar_colors   = ['#3498db','#9b59b6','#1abc9c','#e67e22']
bars = axes[1].bar(model_names, model_scores, color=bar_colors, width=0.5)
axes[1].set_title('Model Accuracy Comparison', fontweight='bold')
axes[1].set_ylim(0, 1.15)
axes[1].axhline(y=max(model_scores), color='red', linestyle='--',
                alpha=0.6, label=f'Best: {max(model_scores):.3f}')
axes[1].legend()
for bar, score in zip(bars, model_scores):
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.02,
                 f'{score:.3f}', ha='center', fontweight='bold')
axes[1].tick_params(axis='x', rotation=15)

# 7.3 WordCloud - Positive reviews
pos_text = ' '.join(df[df['sentiment'] == 'positive']['clean_text'])
wc = WordCloud(width=600, height=400, background_color='white',
               colormap='Greens', max_words=50).generate(pos_text)
axes[2].imshow(wc, interpolation='bilinear')
axes[2].axis('off')
axes[2].set_title('WordCloud — Positive Reviews', fontweight='bold')

plt.tight_layout()
plt.savefig('results.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nSaved: results.png")

# ── 8. CONFUSION MATRIX ───────────────────────────────────────────────
best_name  = max([k for k in results if k != 'VADER (Lexicon)'],
                 key=lambda x: results[x]['accuracy'])
best_preds = results[best_name]['pred']
cm = confusion_matrix(y_test, best_preds,
                      labels=['negative','neutral','positive'])

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['negative','neutral','positive'],
            yticklabels=['negative','neutral','positive'])
plt.title(f'Confusion Matrix — {best_name}', fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: confusion_matrix.png")

# ── 9. SUMMARY ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
for name in sorted(results, key=lambda x: results[x]['accuracy'], reverse=True):
    print(f"  {name:<25} Accuracy: {results[name]['accuracy']:.3f}")
print(f"\n  Best Model: {best_name}")
print("=" * 60)
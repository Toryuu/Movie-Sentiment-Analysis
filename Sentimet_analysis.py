import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import string
from sklearn.feature_extraction.text import CountVectorizer,TfidfTransformer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score,classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import nltk
from nltk.corpus import stopwords
from textblob import TextBlob
import joblib
import os

# Setup NLTK
nltk.download('stopwords', quiet=True)
STOPWORDS_SET = set(stopwords.words('english'))


def text_process(mess):
    nopunc = [char for char in mess if char not in string.punctuation]
    nopunc = ''.join(nopunc)
    return [word for word in nopunc.split() if word.lower() not in STOPWORDS_SET]

MODEL_FILE = 'sentiment_model.pkl'



# 1. LOAD DATA
print("System: Loading dataset...")
df_yelp = pd.read_csv('yelp_fixed_rows.csv')
df_yelp = df_yelp[['Review','Sentiment']]

df_imdb = pd.read_csv('IMDB Dataset.csv')
df_imdb['sentiment'] = df_imdb['sentiment'].map({'positive':1, 'negative':0})

df_imdb = df_imdb.rename(columns={'review': 'Review', 'sentiment':'Sentiment'})

df_imdb = df_imdb.sample(500, random_state=42)

df = pd.concat([df_yelp, df_imdb], ignore_index=True)

print(f"System: Data combined successfully!")
print(f"- Yelp records: {len(df_yelp)}")
print(f"- IMDB records: {len(df_imdb)}")
print(f"- Total Training Data: {len(df)}")

X = df['Review']
y = df['Sentiment']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# 2. TRAIN NAIVE BAYES (MANUAL FINETUNED)
print("\nSystem: Training Naive Bayes...")
pipeline = Pipeline([
    ('bow', CountVectorizer(analyzer=text_process)), # Pecahkan Teks ke Perkataan
    ('tfidf', TfidfTransformer()),                   # Beratkan perkataan yang penting
    ('classifier', MultinomialNB())
])

pipeline.fit(X_train, y_train)
nb_preds = pipeline.predict(X_test)
nb_acc = accuracy_score(y_test, nb_preds)


print("\n---CLASSIFICATION REPORT---")
print(classification_report(y_test, nb_preds))

print("\n---CONFUSION MATRIX---")
cm = confusion_matrix(y_test,nb_preds)
print(cm)


plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Neg', 'Pos'], yticklabels=['Neg', 'Pos'])
plt.title('Confusion Matrix')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.savefig('confusion_matrix.png')
print("--> Confusion Matrix saved as 'confusion_matrix.png'")


# 3. EVALUATE TEXTBLOB (PRE-TRAINED) ON SAME DATA
print("System: Evaluating TextBlob performance...")

def get_blob_sentiment(text):
    # Convert polarity score to 0 or 1 to match dataset labels
    score = TextBlob(text).sentiment.polarity
    return 1 if score > 0 else 0

blob_preds = [get_blob_sentiment(t) for t in X_test]
blob_acc = accuracy_score(y_test, blob_preds)

# 4. SHOW PERFORMANCE COMPARISON
print("\n" + "="*45)
print(f"{'Algorithm':<20} | {'Accuracy Score':<15}")
print("-" * 45)
print(f"{'Naive Bayes (Finetuned)':<20} | {nb_acc:.4f}")
print(f"{'TextBlob (General)':<20} | {blob_acc:.4f}")
print("="*45)

# 5. DUAL LIVE DEMO
def run_dual_demo():
    print("\n[ DUAL-MODEL LIVE DEMO ]")
    print("Type 'exit' to stop.")

    while True:
        text_input = input("\n>> Enter Review: ")
        if text_input.lower() in ['exit', 'quit']: break
        if not text_input.strip(): continue

        probs = pipeline.predict_proba([text_input])[0]
        nb_pred = pipeline.predict([text_input])[0]

        # Naive Bayes Result
        nb_score = probs[nb_pred]
        nb_label = "POS ✅" if nb_pred == 1 else "NEG ❌"
        
        # TextBlob Result
        blob = TextBlob(text_input)
        blob_res = "POS ✅" if blob.sentiment.polarity > 0 else "NEG ❌"
        if blob.sentiment.polarity == 0: blob_res = "NEUTRAL 😐"

        print(f"--- Result ---")
        print(f"Naive Bayes : {nb_label} (Confidence: {nb_score:.2f})")
        print(f"TextBlob    : {blob_res} (Score: {blob.sentiment.polarity:.2f})")

if __name__ == '__main__':
    run_dual_demo()
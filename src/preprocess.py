import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

def load_and_vectorize(csv_path):
    data = pd.read_csv(csv_path)

    data['text'] = data['text'].apply(clean_text)

    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(data['text'])
    y = data['label']

    return X, y, vectorizer

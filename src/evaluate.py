import os
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from preprocess import clean_text

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "svm_model.pkl")
VEC_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "dataset.csv")

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VEC_PATH)

data = pd.read_csv(DATA_PATH)
data['text'] = data['text'].apply(clean_text)

X = vectorizer.transform(data['text'])
y = data['label']

y_pred = model.predict(X)

print(f"Accuracy: {accuracy_score(y, y_pred):.4f}")
print(f"Precision: {precision_score(y, y_pred, average='macro'):.4f}")
print(f"Recall: {recall_score(y, y_pred, average='macro'):.4f}")
print(f"F1 Score: {f1_score(y, y_pred, average='macro'):.4f}")

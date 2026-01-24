import os
import joblib
from preprocess import load_and_vectorize
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "svm_model.pkl")
VEC_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")

X, y, vectorizer = load_and_vectorize(DATA_PATH)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

param_grid = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto']
}

grid = GridSearchCV(SVC(), param_grid, cv=3, n_jobs=-1)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print("Best SVM Parameters:", grid.best_params_)

y_pred = best_model.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, y_pred))

joblib.dump(best_model, MODEL_PATH)
joblib.dump(vectorizer, VEC_PATH)

print("Model and vectorizer saved successfully.")

import joblib
import numpy as np
from sklearn.metrics import precision_score, recall_score, confusion_matrix


test_X, test_y = joblib.load("data/processed/test_data.joblib")
modelo = joblib.load("models/hotel_model.joblib")
probs = modelo.predict_proba(test_X)[:, 1]

for umbral in [0.3, 0.4, 0.5, 0.6, 0.7]:
    preds = (probs >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(test_y, preds).ravel()
    print(f"Umbral {umbral:.1f} | Precision: {precision_score(test_y, preds):.3f} | Recall: {recall_score(test_y, preds):.3f} | FP: {fp} | FN: {fn}")

# predict_demo.py
import sys
import joblib

MODEL_PATH = 'models/sentiment_nb.joblib'

def main():
    if len(sys.argv) < 2:
        print('Usage: python predict_demo.py "Your review text here"')
        return
    text = " ".join(sys.argv[1:])
    model = joblib.load(MODEL_PATH)
    pred = model.predict([text])[0]
    print(f"Prediction: {pred}")
    # Show confidence if the classifier supports it
    clf = model.named_steps.get('clf')
    if hasattr(clf, 'predict_proba'):
        proba = model.predict_proba([text])[0]
        labels = clf.classes_
        conf = {lbl: float(p) for lbl, p in zip(labels, proba)}
        print(f"Confidence: {conf}")

if __name__ == "__main__":
    main()
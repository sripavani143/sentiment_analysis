# # train_sentiment.py
# import os
# import pandas as pd
# import re
# import nltk
# from nltk.corpus import stopwords
# from nltk.stem import WordNetLemmatizer
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.model_selection import train_test_split
# from sklearn.naive_bayes import MultinomialNB
# from sklearn.pipeline import Pipeline
# from sklearn.metrics import accuracy_score, classification_report
# from sklearn.base import BaseEstimator, TransformerMixin
# import joblib

# # Ensure NLTK data available (safe no-op if already downloaded)
# nltk.download('punkt', quiet=True)
# nltk.download('stopwords', quiet=True)
# nltk.download('wordnet', quiet=True)
# nltk.download('omw-1.4', quiet=True)

# class NLTKPreprocessor(BaseEstimator, TransformerMixin):
#     def _init_(self, do_lemmatize=True):
#         self.stop_words = set(stopwords.words('english'))
#         self.lemmatizer = WordNetLemmatizer() if do_lemmatize else None
#         self.do_lemmatize = do_lemmatize

#     def clean_text(self, text: str) -> str:
#         if not isinstance(text, str):
#             return ""
#         text = text.lower()
#         text = re.sub(r"[^a-zA-Z']+", ' ', text)
#         tokens = nltk.word_tokenize(text)
#         tokens = [t for t in tokens if t not in self.stop_words and len(t) > 1]
#         if self.do_lemmatize:
#             tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
#         return " ".join(tokens)

#     def fit(self, X, y=None):
#         return self

#     def transform(self, X):
#         return [self.clean_text(x) for x in X]

# def load_data(csv_path: str):
#     df = pd.read_csv(csv_path)
#     if 'text' not in df.columns or 'label' not in df.columns:
#         raise ValueError("CSV must have columns: text, label")
#     df = df.dropna(subset=['text', 'label'])
#     df['label'] = df['label'].str.strip().str.lower()
#     allowed = {'positive', 'negative'}
#     df = df[df['label'].isin(allowed)]
#     return df

# def build_pipeline():
#     pre = NLTKPreprocessor(do_lemmatize=True)
#     tfidf = TfidfVectorizer(
#         ngram_range=(1,2),
#         min_df=2,
#         max_df=0.9,
#         sublinear_tf=True
#     )
#     clf = MultinomialNB()
#     return Pipeline([('prep', pre), ('tfidf', tfidf), ('clf', clf)])

# def main():
#     data_path = os.environ.get('DATA_CSV', 'data/reviews.csv')
#     model_out = os.environ.get('MODEL_OUT', 'models/sentiment_nb.joblib')
#     os.makedirs(os.path.dirname(model_out), exist_ok=True)

#     df = load_data(data_path)
#     X = df['text'].values
#     y = df['label'].values

#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=42, stratify=y
#     )

#     model = build_pipeline()
#     model.fit(X_train, y_train)

#     y_pred = model.predict(X_test)
#     acc = accuracy_score(y_test, y_pred)
#     print(f"Accuracy: {acc:.4f}")
#     print("Classification report:")
#     print(classification_report(y_test, y_pred, digits=4))

#     joblib.dump(model, model_out)
#     print(f"Saved model to {model_out}")

# if __name__ == "__main__":
#     main()

# train_sentiment.py
# from ml_components import build_pipeline
import os
import re
import joblib
import nltk
import pandas as pd
import os, nltk
# nltk.data.path.append(os.path.abspath("nltk_data"))
from ml_components import build_pipeline
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
# import os, nltk
# nltk.data.path.append(os.path.expanduser(r"C:UserskonsaAppDataRoamingltk_data"))
# import os, nltk
nltk.data.path.append(os.path.abspath("nltk_data"))

# Ensure NLTK data is available (safe if already installed)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

DATA_ENV = 'DATA_CSV'
MODEL_ENV = 'MODEL_OUT'

def read_csv_robust(path: str) -> pd.DataFrame:
    """
    Read CSV with best-effort encoding handling and strict header validation.
    Accepts UTF-8 first, then falls back to latin-1 if needed.
    Normalizes header whitespace and case before validation.
    """
    # Try UTF-8, then latin-1
    for enc in ('utf-8', 'latin-1'):
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError:
            df = None
            continue
    if df is None:
        raise UnicodeDecodeError("utf-8/latin-1", b"", 0, 1, "unable to decode the CSV; please re-save as UTF-8")

    # Normalize column names: strip spaces, lowercase
    df.columns = [c.strip().lower() for c in df.columns]

    # Validate required columns exactly
    required = {'text', 'label'}
    if not required.issubset(set(df.columns)):
        raise ValueError("CSV must have columns: text, label")

    # Keep only the needed columns and drop empties
    df = df[['text', 'label']].copy()
    df = df.dropna(subset=['text', 'label'])
    # Normalize labels
    df['label'] = df['label'].astype(str).str.strip().str.lower()
    # Filter to allowed labels
    allowed = {'positive', 'negative'}
    df = df[df['label'].isin(allowed)]

    if df.empty:
        raise ValueError("After cleaning, no rows remain. Check labels are only 'positive' or 'negative' and not blank.")

    return df

# class NLTKPreprocessor(BaseEstimator, TransformerMixin):
    # def __init__(self, do_lemmatize=True):
    #     self.stop_words = set(stopwords.words('english'))
    #     self.lemmatizer = WordNetLemmatizer() if do_lemmatize else None
    #     self.do_lemmatize = do_lemmatize

    # def clean_text(self, text: str) -> str:
    #     if not isinstance(text, str):
    #         return ""
    #     text = text.lower()
    #     # keep letters and apostrophes, remove other chars/numbers
    #     text = re.sub(r"[^a-zA-Z']+", ' ', text)
    #     tokens = nltk.word_tokenize(text)
    #     tokens = [t for t in tokens if t not in self.stop_words and len(t) > 1]
    #     if self.do_lemmatize:
    #         tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
    #     return " ".join(tokens)

    # def fit(self, X, y=None):
    #     return self

    # def transform(self, X):
    #     return [self.clean_text(x) for x in X]

# def build_pipeline():
#     pre = NLTKPreprocessor(do_lemmatize=True)
#     tfidf = TfidfVectorizer(
#         ngram_range=(1, 2),
#         min_df=1,          # set to 1 so tiny datasets work
#         max_df=0.95,
#         sublinear_tf=True
#     )
#     clf = MultinomialNB()
#     return Pipeline([('prep', pre), ('tfidf', tfidf), ('clf', clf)])

def main():
    # Paths (env vars allow overrides)
    data_path = os.environ.get(DATA_ENV, os.path.join('data', 'reviews.csv'))
    model_out = os.environ.get(MODEL_ENV, os.path.join('models', 'sentiment_nb.joblib'))

    # Friendly path checks
    if not os.path.isfile(data_path):
        raise FileNotFoundError(f"Could not find dataset at: {data_path}. Ensure the file exists and the header is 'text,label'.")

    # Load data robustly
    df = read_csv_robust(data_path)

    X = df['text'].values
    y = df['label'].values

    # Use stratify only if both classes exist in sufficient qty
    test_size = 0.2 if len(df) >= 10 else 0.25
    stratify = y if len(set(y)) > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify
        )

    model = build_pipeline()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("Classification report:")
    print(classification_report(y_test, y_pred, digits=4))

    # Ensure output folder exists and save
    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    joblib.dump(model, model_out)
    print(f"Saved model to {model_out}")

if __name__ == "__main__":
    main()
# ml_components.py
import re, nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
# from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

class NLTKPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, do_lemmatize: bool = True):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer() if do_lemmatize else None
        self.do_lemmatize = do_lemmatize
    def clean_text(self, text: str) -> str:
        if not isinstance(text, str): return ""
        text = re.sub(r"[^a-zA-Z']+", ' ', text.lower())
        tokens = nltk.word_tokenize(text)
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 1]
        if self.do_lemmatize:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        return " ".join(tokens)
    def fit(self, X, y=None): return self
    def transform(self, X): return [self.clean_text(x) for x in X]

def build_pipeline():
    pre = NLTKPreprocessor(do_lemmatize=False)
    tfidf = TfidfVectorizer(ngram_range=(1,2), min_df=1, max_df=0.95, sublinear_tf=True, norm="l2")
    
    clf = MultinomialNB(alpha=0.3)
    # clf = LogisticRegression(max_iter=400, class_weight='balanced', c=2.0, solver="liblinear")
    return Pipeline([('prep', pre), ('tfidf', tfidf), ('clf', clf)])
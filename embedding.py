import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
import joblib

class EmbeddingManager:
    """
    Handles Feature Engineering for NLP parts:
    a) TF-IDF (baseline)
    b) Sentence Transformers (all-MiniLM-L6-v2)
    """
    def __init__(self, use_transformer=False):
        self.use_transformer = use_transformer
        if self.use_transformer:
            # Transformer Upgrade (Advanced Requirement): all-MiniLM-L6-v2
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
        else:
            self.model = TfidfVectorizer(stop_words='english')
            
    def fit_transform(self, texts):
        if self.use_transformer:
            embeddings = self.model.encode(texts)
            return np.array(embeddings)
        else:
            embeddings = self.model.fit_transform(texts)
            joblib.dump(self.model, "tfidf_vectorizer.pkl")
            return embeddings.toarray()
            
    def transform(self, texts):
        if self.use_transformer:
            return np.array(self.model.encode(texts))
        else:
            vectorizer = joblib.load("tfidf_vectorizer.pkl")
            return vectorizer.transform(texts).toarray()

    def get_embedding(self, text):
        return self.transform([text])[0]

if __name__ == "__main__":
    texts = ["python machine learning sql", "java kubernetes docker aws"]
    
    print("TF-IDF Embeddings:")
    manager_basic = EmbeddingManager(use_transformer=False)
    print(manager_basic.fit_transform(texts))
    
    print("\nTransformer Embeddings:")
    manager_transformer = EmbeddingManager(use_transformer=True)
    print(manager_transformer.fit_transform(texts).shape)

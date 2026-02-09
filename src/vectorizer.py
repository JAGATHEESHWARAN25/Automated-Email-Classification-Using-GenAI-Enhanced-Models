from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
import numpy as np
# Note: Real FastText requires building a model, here we might simulate or skip if complex
# For Transformers, we use a simple tokenizer approach or use HuggingFace pipeline features

class TfidfFeatureExtractor:
    def __init__(self, max_features=5000):
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
    
    def transform(self, X):
        return self.get_embeddings(X)

    def save(self, filepath):
        # Transformers don't need saving if just using pretrained, but we might want to save configuration
        pass 

    @classmethod
    def load(cls, filepath):
        return cls()

class TfidfFeatureExtractor:
    def __init__(self, max_features=5000):
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
    
    def fit_transform(self, X):
        return self.vectorizer.fit_transform(X)
    
    def transform(self, X):
        return self.vectorizer.transform(X)

    def save(self, filepath):
        import joblib
        joblib.dump(self.vectorizer, filepath)
        print(f"Vectorizer saved to {filepath}")

    @classmethod
    def load(cls, filepath):
        import joblib
        extractor = cls()
        extractor.vectorizer = joblib.load(filepath)
        return extractor

class TransformerFeatureExtractor:
    """
    Uses a small Hugging Face model to get embeddings.
    Warning: This is computationally expensive on CPU.
    """
    def __init__(self, model_name='distilbert-base-uncased'):
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model.to(self.device)
            print(f"Transformer initialized on {self.device}")
        except Exception as e:
            print(f"Error initializing Transformer: {e}")
            self.model = None

    def get_embeddings(self, texts, batch_size=32):
        if self.model is None:
            return None
        
        all_embeddings = []
        import torch
        
        # Simple batch processing
        total = len(texts)
        for i in range(0, total, batch_size):
            batch_texts = texts[i:i+batch_size].tolist()
            inputs = self.tokenizer(batch_texts, padding=True, truncation=True, return_tensors="pt", max_length=64).to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            # Use CLS token embedding (first token)
            embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            all_embeddings.append(embeddings)
            
            if (i // batch_size) % 10 == 0:
                print(f"Processed {i}/{total} samples via Transformer...")
                
        return np.vstack(all_embeddings)

    def fit_transform(self, X):
        return self.get_embeddings(X)
    
    def transform(self, X):
        return self.get_embeddings(X)

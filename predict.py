import argparse
import os
from src.vectorizer import TfidfFeatureExtractor, TransformerFeatureExtractor
from src.classifier import EmailClassifier

def predict_email(text, model_path, vectorizer_path, vectorizer_type='tfidf', model_type='nb'):
    # Load Vectorizer
    if vectorizer_type == 'tfidf':
        vectorizer = TfidfFeatureExtractor.load(vectorizer_path)
    else:
        vectorizer = TransformerFeatureExtractor() # Re-init pretrained
    
    # Load Model
    classifier = EmailClassifier.load(model_path, model_type=model_type)
    
    # Predict
    features = vectorizer.transform([text])
    prediction = classifier.predict(features)[0]
    probabilities = classifier.predict_proba(features)[0]
    
    return prediction, probabilities

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict email category")
    parser.add_argument('--text', type=str, required=True, help='Email text to classify')
    parser.add_argument('--model_path', type=str, default='models/model_nb.joblib', help='Path to saved model')
    parser.add_argument('--vectorizer_path', type=str, default='models/vectorizer.joblib', help='Path to saved vectorizer')
    parser.add_argument('--model_type', type=str, default='nb', help='Model type (nb, svm, rf, lr)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.model_path) or not os.path.exists(args.vectorizer_path):
        print("Model or vectorizer not found. Train the model first.")
        exit(1)

    category, probs = predict_email(args.text, args.model_path, args.vectorizer_path, model_type=args.model_type)
    print(f"\nPrediction: {category}")
    print(f"Probabilities: {probs}")

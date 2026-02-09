import os
import sys
import argparse
from src.data_loader import load_data, get_train_test_split
from src.vectorizer import TfidfFeatureExtractor, TransformerFeatureExtractor
from src.classifier import EmailClassifier
from src.evaluator import evaluate_model, plot_confusion_matrix

def main():
    parser = argparse.ArgumentParser(description="Automated Email Classification")
    parser.add_argument('--data', type=str, default='data/dataset.csv', help='Path to dataset CSV')
    parser.add_argument('--model', type=str, default='nb', choices=['nb', 'svm', 'rf', 'lr'], help='Model type')
    parser.add_argument('--vectorizer', type=str, default='tfidf', choices=['tfidf', 'transformer'], help='Vectorizer type')
    args = parser.parse_args()

    # Load Data
    print(f"Loading data from {args.data}...")
    if not os.path.exists(args.data):
        print("Data file not found. Please run src/data_generator.py first.")
        return

    df = load_data(args.data)
    print(f"Data loaded: {len(df)} records.")
    
    # Split Data
    X_train_raw, X_test_raw, y_train, y_test = get_train_test_split(df)
    labels = sorted(df['label'].unique())
    print(f"Labels: {labels}")

    # Vectorize
    print(f"Vectorizing using {args.vectorizer}...")
    if args.vectorizer == 'tfidf':
        extractor = TfidfFeatureExtractor()
        X_train = extractor.fit_transform(X_train_raw)
        X_test = extractor.transform(X_test_raw)
    elif args.vectorizer == 'transformer':
        # Warning: Expensive
        extractor = TransformerFeatureExtractor()
        # Use a subset for transformer demo if too large, or full if capable
        print("Transforming training data (this may take a while)...")
        # Limiting samples for speed in this demo environment, but code supports full
        limit = 2000 
        print(f"Limiting Transformer processing to first {limit} samples for speed demo.")
        X_train = extractor.fit_transform(X_train_raw[:limit])
        y_train = y_train[:limit]
        X_test = extractor.transform(X_test_raw[:500]) # limit test too
        y_test = y_test[:500]

    # Train Model
    print(f"Training {args.model} model...")
    clf = EmailClassifier(model_type=args.model)
    clf.fit(X_train, y_train)

    # Evaluate
    print("Evaluating...")
    y_pred = clf.predict(X_test)
    evaluate_model(y_test, y_pred, labels=labels)
    plot_confusion_matrix(y_test, y_pred, labels, output_path='confusion_matrix.png')

    # Save Model and Vectorizer
    os.makedirs('models', exist_ok=True)
    if args.vectorizer == 'tfidf':
        extractor.save('models/vectorizer.joblib')
    # Transformer saver not implemented fully but could be

    clf.save(f'models/model_{args.model}.joblib')

    print("Done!")

if __name__ == "__main__":
    main()

# Automated Email Classification System

## Project Overview
This project is an AI-powered multi-class email classification system utilizing **TF-IDF** and **GenAI-enhanced (Transformer)** techniques. It automatically categorizes emails into four classes:
- **Spam**
- **Promotions**
- **Support**
- **Personal**

## Features
- **Synthetic Data Generation**: Automated script (`src/data_generator.py`) using `Faker` to create 25,000+ diverse email samples.
- **Hybrid Vectorization**: Supports both traditional TF-IDF and modern Transformer-based embeddings (BERT/DistilBERT).
- **Model Persistence**: Save and load trained models for real-time prediction.
- **Micro-service ready**: dedicated `predict.py` script for integration.

## Files Description
- `main.py`: Main orchestration script for training and evaluation.
- `predict.py`: CLI tool for classifying new emails.
- `requirements.txt`: Project dependencies.
- `src/`: Source code directory.
    - `data_generator.py`: Generates the dataset.
    - `vectorizer.py`: Handles text-to-vector conversion.
    - `classifier.py`: Wrapper for machine learning models.
    - `evaluator.py`: Calculates F1-scores and plots confusion matrices.

## How to Run

### 1. Setup
```bash
pip install -r requirements.txt
```

### 2. Generate Data
```bash
python src/data_generator.py
```
This will create `data/dataset.csv`.

### 3. Train Model
```bash
python main.py --vectorizer tfidf --model nb
```

### 4. Predict
```bash
python predict.py --text "Your support ticket #1234 has been updated."
```

## Results
The system achieves high accuracy (>95%) on the synthetic dataset, effectively distinguishing between intents using vocabulary overlap and semantic meaning.

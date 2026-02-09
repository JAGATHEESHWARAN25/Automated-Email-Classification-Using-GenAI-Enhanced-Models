import pandas as pd
import string

def load_data(filepath):
    """
    Loads dataset from a CSV file.
    Assumes columns: 'text', 'label'
    """
    try:
        df = pd.read_csv(filepath)
        # Drop rows with missing values
        df.dropna(subset=['text', 'label'], inplace=True)
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None

def preprocess_text(text):
    """
    Basic text preprocessing:
    - Lowercase
    - Remove punctuation (optional, can be adjusted)
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # text = text.translate(str.maketrans('', '', string.punctuation)) # Keep punctuation for nuances
    return text.strip()

def get_train_test_split(df, test_size=0.2, random_state=42):
    """
    Splits data into train and test sets.
    """
    from sklearn.model_selection import train_test_split
    X = df['text'].apply(preprocess_text)
    y = df['label']
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

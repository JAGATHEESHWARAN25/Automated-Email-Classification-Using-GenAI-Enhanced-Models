from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def evaluate_model(y_true, y_pred, labels=None):
    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=labels))
    
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score (Weighted): {f1:.4f}")
    
    return acc, f1

def plot_confusion_matrix(y_true, y_pred, labels, output_path='confusion_matrix.png'):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    try:
        plt.savefig(output_path)
        print(f"Confusion matrix saved to {output_path}")
    except Exception as e:
        print(f"Could not save confusion matrix: {e}")

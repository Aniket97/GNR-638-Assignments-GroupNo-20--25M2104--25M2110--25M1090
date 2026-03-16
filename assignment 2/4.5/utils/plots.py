import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.metrics import confusion_matrix
import seaborn as sns


def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_path=None):
    """Plot training and validation curves
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss curve
    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss')
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy curve
    ax2.plot(epochs, train_accs, 'b-', label='Train Accuracy')
    ax2.plot(epochs, val_accs, 'r-', label='Val Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names=None, save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    
    plt.close()


def plot_corruption_robustness(corruption_results, save_path=None):
    corruption_types = list(corruption_results.keys())
    accuracies = list(corruption_results.values())
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(corruption_types, accuracies, color='steelblue')
    plt.xlabel('Corruption Type')
    plt.ylabel('Accuracy')
    plt.title('Model Robustness to Different Corruptions')
    plt.xticks(rotation=45, ha='right')
    plt.ylim([0, 1])
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    
    plt.close()


def plot_few_shot_results(num_shots, accuracies, save_path=None):
    plt.figure(figsize=(8, 6))
    plt.plot(num_shots, accuracies, 'o-', linewidth=2, markersize=8, color='steelblue')
    plt.xlabel('Number of Shots')
    plt.ylabel('Accuracy')
    plt.title('Few-Shot Learning Performance')
    plt.grid(True, alpha=0.3)
    
    for x, y in zip(num_shots, accuracies):
        plt.text(x, y + 0.01, f'{y:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
    
    plt.close()
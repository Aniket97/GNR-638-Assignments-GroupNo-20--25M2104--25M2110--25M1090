import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


class MetricCalculator:
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.predictions = []
        self.targets = []
    
    def update(self, preds, targets):
        """Update metrics with new predictions and targets
        """
        if isinstance(preds, np.ndarray):
            preds = preds.flatten().tolist()
        else:
            preds = preds.flatten().tolist()
        
        if isinstance(targets, np.ndarray):
            targets = targets.flatten().tolist()
        else:
            targets = targets.flatten().tolist()
        
        self.predictions.extend(preds)
        self.targets.extend(targets)
    
    def compute(self):
        if len(self.predictions) == 0:
            return {
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0
            }
        
        accuracy = accuracy_score(self.targets, self.predictions)
        precision = precision_score(self.targets, self.predictions, average='weighted', zero_division=0)
        recall = recall_score(self.targets, self.predictions, average='weighted', zero_division=0)
        f1 = f1_score(self.targets, self.predictions, average='weighted', zero_division=0)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    def get_confusion_matrix(self):
        return confusion_matrix(self.targets, self.predictions)
    
    def get_classification_report(self, target_names=None):
        return classification_report(
            self.targets, self.predictions,
            target_names=target_names, zero_division=0
        )
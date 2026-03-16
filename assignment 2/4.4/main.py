import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import numpy as np
from tqdm import tqdm
import json
from PIL import Image, ImageFilter, ImageOps
import cv2

from config import *
from utils.seed import set_seed
from utils.metrics import MetricCalculator
from models.model_loader import load_model


class CorruptionTransform:
    """Apply corruption to images"""
    
    def __init__(self, corruption_type, severity):
        self.corruption_type = corruption_type
        self.severity = severity  # 1-5
    
    def __call__(self, img):
        """Apply corruption to PIL image"""
        if self.corruption_type == "gaussian_noise":
            return self.gaussian_noise(img)
        elif self.corruption_type == "salt_and_pepper":
            return self.salt_and_pepper(img)
        elif self.corruption_type == "motion_blur":
            return self.motion_blur(img)
        elif self.corruption_type == "brightness":
            return self.brightness(img)
        elif self.corruption_type == "contrast":
            return self.contrast(img)
        elif self.corruption_type == "rotation":
            return self.rotation(img)
        elif self.corruption_type == "shear":
            return self.shear(img)
        else:
            return img
    
    def gaussian_noise(self, img):
        img_arr = np.array(img, dtype=np.float32) / 255.0
        noise = np.random.normal(0, self.severity * 0.1, img_arr.shape)
        corrupted = np.clip(img_arr + noise, 0, 1) * 255
        return Image.fromarray(corrupted.astype(np.uint8))
    
    def salt_and_pepper(self, img):
        img_arr = np.array(img, dtype=np.uint8)
        noise_fraction = self.severity * 0.05
        
        salt_mask = np.random.random(img_arr.shape[:2]) < noise_fraction / 2
        img_arr[salt_mask] = 255
        
        pepper_mask = np.random.random(img_arr.shape[:2]) < noise_fraction / 2
        img_arr[pepper_mask] = 0
        
        return Image.fromarray(img_arr)
    
    def motion_blur(self, img):
        img_arr = np.array(img, dtype=np.uint8)
        kernel_size = 3 + self.severity * 2
        kernel_size = int(kernel_size)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        kernel = kernel / kernel.sum()
        
        if len(img_arr.shape) == 3:
            corrupted = cv2.filter2D(img_arr, -1, kernel)
        else:
            corrupted = cv2.filter2D(img_arr, -1, kernel)
        
        return Image.fromarray(corrupted.astype(np.uint8))
    
    def brightness(self, img):
        factor = 1 + (self.severity * 0.2)
        return ImageOps.brightness(img, factor)
    
    def contrast(self, img):
        factor = 1 + (self.severity * 0.2)
        return ImageOps.contrast(img, factor)
    
    def rotation(self, img):
        angle = self.severity * 10
        return img.rotate(angle)
    
    def shear(self, img):
        img_arr = np.array(img, dtype=np.float32)
        shear_factor = self.severity * 0.1
        
        shear_matrix = np.array([
            [1, shear_factor, 0],
            [0, 1, 0]
        ], dtype=np.float32)
        
        h, w = img_arr.shape[:2]
        if len(img_arr.shape) == 3:
            corrupted = cv2.warpAffine(img_arr, shear_matrix, (w, h))
        else:
            corrupted = cv2.warpAffine(img_arr, shear_matrix, (w, h))
        
        return Image.fromarray(corrupted.astype(np.uint8))


def evaluate_on_corruption(model, test_loader, corruption_type, severity, device):
    """Evaluate model on corrupted images
    """
    model.eval()
    metric_calc = MetricCalculator()
    
    with torch.no_grad():
        for images, labels in test_loader:
            # Apply corruption to PIL images before conversion to tensor
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            metric_calc.update(preds, labels.cpu().numpy())
    
    metrics = metric_calc.compute()
    return metrics['accuracy']


def get_test_loader(corruption_type, severity, batch_size):
    """Create test loader with corrupted images"""
    corruption = CorruptionTransform(corruption_type, severity)
    
    transform = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        corruption,
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    dataset = ImageFolder(str(DATASET_ROOT), transform=transform)
    
    # Use only test split
    total_size = len(dataset)
    test_size = int(TEST_SPLIT * total_size)
    remaining_size = total_size - test_size
    val_size = int(VALIDATION_SPLIT * remaining_size)
    train_size = remaining_size - val_size
    
    _, _, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
    return test_loader


def corruption_robustness_test(model_name=MODEL_NAME, batch_size=BATCH_SIZE):
    """Test model robustness to different corruptions
    """
    set_seed(42)
    device = DEVICE
    
    # Load pretrained model
    print(f"Loading pretrained model: {model_name}")
    model, _ = load_model(model_name, NUM_CLASSES, pretrained=True, device=device)
    
    results = {}
    
    # Evaluate on clean images first
    print("\nEvaluating on clean images...")
    clean_transform = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    clean_dataset = ImageFolder(str(DATASET_ROOT), transform=clean_transform)
    total_size = len(clean_dataset)
    test_size = int(TEST_SPLIT * total_size)
    remaining_size = total_size - test_size
    val_size = int(VALIDATION_SPLIT * remaining_size)
    train_size = remaining_size - val_size
    
    _, _, clean_test_dataset = random_split(
        clean_dataset, [train_size, val_size, test_size]
    )
    
    clean_test_loader = DataLoader(clean_test_dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
    
    model.eval()
    metric_calc = MetricCalculator()
    
    with torch.no_grad():
        for images, labels in clean_test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            metric_calc.update(preds, labels.cpu().numpy())
    
    clean_acc = metric_calc.compute()['accuracy']
    results['clean'] = clean_acc
    print(f"Clean accuracy: {clean_acc:.4f}")
    
    # Evaluate on corrupted images
    print(f"\nEvaluating on corrupted images...")
    for corruption_type in CORRUPTION_TYPES:
        print(f"\n{corruption_type}:")
        results[corruption_type] = {}
        
        for severity in CORRUPTION_SEVERITY_LEVELS:
            try:
                test_loader = get_test_loader(corruption_type, severity, batch_size)
                accuracy = evaluate_on_corruption(model, test_loader, corruption_type, severity, device)
                results[corruption_type][f"severity_{severity}"] = accuracy
                print(f"  Severity {severity}: {accuracy:.4f}")
            except Exception as e:
                print(f"  Severity {severity}: Error - {str(e)}")
                results[corruption_type][f"severity_{severity}"] = 0.0
    
    # Compute average corruption accuracy
    all_corrupted_accs = []
    for corruption_type in CORRUPTION_TYPES:
        for severity in CORRUPTION_SEVERITY_LEVELS:
            key = f"severity_{severity}"
            if key in results[corruption_type]:
                all_corrupted_accs.append(results[corruption_type][key])
    
    avg_corrupted_acc = np.mean(all_corrupted_accs) if all_corrupted_accs else 0.0
    results['average_corrupted'] = avg_corrupted_acc
    results['corruption_drop'] = clean_acc - avg_corrupted_acc
    
    print(f"\n{'='*50}")
    print(f"Clean accuracy: {clean_acc:.4f}")
    print(f"Average corrupted accuracy: {avg_corrupted_acc:.4f}")
    print(f"Corruption drop: {results['corruption_drop']:.4f}")
    
    # Save results
    results_path = RESULTS_DIR / "corruption_robustness_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {results_path}")
    
    return results


if __name__ == "__main__":
    results = corruption_robustness_test()
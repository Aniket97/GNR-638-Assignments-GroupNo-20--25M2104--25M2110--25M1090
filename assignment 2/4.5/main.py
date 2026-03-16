

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms
from torchvision.models import (
    resnet50, ResNet50_Weights,
    densenet121, DenseNet121_Weights,
    efficientnet_b0, EfficientNet_B0_Weights,
)
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from config import *
from utils.seed import set_seed



class FeatureExtractor(nn.Module):
    def __init__(self, model, layers):
        super().__init__()
        self.model = model
        self.layers = layers
        self.features = {}

        for name, module in model.named_modules():
            if name in layers:
                module.register_forward_hook(self._save_output(name))

    def _save_output(self, name):
        def hook(module, inp, out):
            self.features[name] = out.detach()
        return hook

    def forward(self, x):
        _ = self.model(x)
        return self.features



def get_loader():
    transform = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    dataset = ImageFolder(DATASET_ROOT, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,            # must be False to keep index alignment
        num_workers=NUM_WORKERS,
    )
    return loader, dataset



def extract_features(model, layers, loader, device):
    extractor = FeatureExtractor(model, layers).to(device)
    model.eval()

    feats = {l: [] for l in layers}
    labels = []

    with torch.no_grad():
        for images, y in loader:
            images = images.to(device)
            outputs = extractor(images)

            for l in layers:
                f = outputs[l]
                # pool spatial dimensions if feature map (B, C, H, W)
                if f.ndim == 4:
                    f = F.adaptive_avg_pool2d(f, (1, 1))
                f = f.view(f.size(0), -1)
                feats[l].append(f.cpu())

            labels.append(y)

    feats = {l: torch.cat(feats[l]) for l in layers}
    labels = torch.cat(labels)
    return feats, labels


def train_probe(features, labels):
    """Train a linear probe and return held-out validation accuracy."""
    X = features.numpy()
    y = labels.numpy()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = LogisticRegression(
        max_iter=2000,
        solver='lbfgs',
        C=1.0,
    )
    clf.fit(X_train, y_train)
    return clf.score(X_val, y_val)


def feature_norm(features):
    norms = torch.norm(features, dim=1)
    return norms.mean().item(), norms.std().item()

def build_fixed_subset_indices(labels, classes=30, samples=30):
    """
    Build a fixed set of indices covering `classes` classes,
    `samples` samples each.  Call once; reuse across all models/layers.
    """
    idx = []
    for c in range(classes):
        c_idx = (labels == c).nonzero().reshape(-1)[:samples]
        idx.append(c_idx)
    return torch.cat(idx)

def plot_pca(features, labels, title):
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(features)

    plt.figure(figsize=(6, 6))
    plt.scatter(reduced[:, 0], reduced[:, 1], c=labels, cmap='tab20', s=8, alpha=0.7)
    plt.title(title)
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"{title}_pca.png", dpi=120)
    plt.close()


def plot_accuracy(layers, accs, model_name):
    depths = list(range(1, len(layers) + 1))

    plt.figure()
    plt.plot(depths, accs, marker='o')
    plt.xticks(depths, [f"L{d}\n({l})" for d, l in zip(depths, layers)], fontsize=8)
    plt.xlabel("Layer Depth")
    plt.ylabel("Validation Accuracy")
    plt.title(f"{model_name} – Linear Probe Accuracy vs Depth")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"{model_name}_probe_accuracy.png", dpi=120)
    plt.close()


def load_backbone(model_name):
    if model_name == "resnet50":
        model = resnet50(weights=ResNet50_Weights.DEFAULT)
        layers = ["layer1", "layer3", "layer4"]

    elif model_name == "densenet121":
        model = densenet121(weights=DenseNet121_Weights.DEFAULT)
        layers = [
            "features.denseblock1",
            "features.denseblock3",
            "features.denseblock4",
        ]

    elif model_name == "efficientnet_b0":
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        layers = ["features.2", "features.4", "features.6"]

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model, layers


def evaluate_model(model_name, fixed_indices):
    device = DEVICE
    print(f"\n{'='*50}\nEvaluating {model_name}\n{'='*50}")

    loader, dataset = get_loader()
    model, layers = load_backbone(model_name)
    model = model.to(device)

    feats, labels = extract_features(model, layers, loader, device)

    results = {}
    accs = []

    for l in layers:
        f = feats[l]

        val_acc = train_probe(f, labels)
        mean_norm, std_norm = feature_norm(f)

        print(f"\n  Layer : {l}")
        print(f"  Val Acc      : {val_acc:.4f}")
        print(f"  Norm mean    : {mean_norm:.4f}  ±  {std_norm:.4f}")

        results[l] = dict(val_acc=val_acc, norm_mean=mean_norm, norm_std=std_norm)
        accs.append(val_acc)

        subset_f = f[fixed_indices].numpy()
        subset_y = labels[fixed_indices].numpy()
        plot_pca(subset_f, subset_y, f"{model_name}_{l}")

    plot_accuracy(layers, accs, model_name)
    return results



if __name__ == "__main__":
    set_seed(42)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    _, first_dataset = get_loader()
    all_labels = torch.tensor([s[1] for s in first_dataset.samples])
    fixed_indices = build_fixed_subset_indices(all_labels, classes=30, samples=30)

    evaluate_model("resnet50",       fixed_indices)
    evaluate_model("densenet121",    fixed_indices)
    evaluate_model("efficientnet_b0", fixed_indices)
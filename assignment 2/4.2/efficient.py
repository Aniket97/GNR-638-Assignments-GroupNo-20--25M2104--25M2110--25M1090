import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
import numpy as np
import random
from pathlib import Path

# config
DATASET_ROOT = Path("dataset")

INPUT_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0
EPOCHS = 10
LR = 1e-3

TEST_SPLIT = 0.1
VALIDATION_SPLIT = 0.1

SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# seed
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

def get_data_loaders(batch_size, num_workers):

    transform = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485,0.456,0.406],
            std=[0.229,0.224,0.225]
        )
    ])

    full_dataset = ImageFolder(str(DATASET_ROOT), transform=transform)

    total_size = len(full_dataset)

    test_size = int(TEST_SPLIT * total_size)
    remaining_size = total_size - test_size

    val_size = int(VALIDATION_SPLIT * remaining_size)
    train_size = remaining_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_dataset, val_loader, test_loader, full_dataset


def create_subset(dataset, percentage):

    size = int(len(dataset) * percentage)

    indices = list(range(len(dataset)))
    random.shuffle(indices)

    subset_indices = indices[:size]

    return Subset(dataset, subset_indices)

# model: Linear Probe - efficientnet_b0
def build_model(num_classes):

    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

    # Freeze backbone
    for param in model.parameters():
        param.requires_grad = False

    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(in_features, num_classes)

    model = model.to(DEVICE)

    return model


def compute_accuracy(model, loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            preds = torch.argmax(outputs, dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total


def train_model(train_loader, val_loader, num_classes):

    model = build_model(num_classes)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.classifier[1].parameters(),
        lr=LR
    )

    for epoch in range(EPOCHS):

        model.train()

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    train_acc = compute_accuracy(model, train_loader)
    val_acc = compute_accuracy(model, val_loader)

    return train_acc, val_acc


def main():

    train_dataset, val_loader, test_loader, full_dataset = get_data_loaders(
        BATCH_SIZE,
        NUM_WORKERS
    )

    num_classes = len(full_dataset.classes)

    results = {}

    for pct in [1.0, 0.2, 0.05]:

        print("\n==============================")
        print(f"Training with {int(pct*100)}% of training data")
        print("==============================")

        subset = create_subset(train_dataset, pct)

        train_loader = DataLoader(
            subset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS
        )

        train_acc, val_acc = train_model(
            train_loader,
            val_loader,
            num_classes
        )

        gap = train_acc - val_acc

        results[pct] = {
            "train_acc": train_acc,
            "val_acc": val_acc,
            "gap": gap
        }

        print(f"Train Accuracy: {train_acc:.4f}")
        print(f"Validation Accuracy: {val_acc:.4f}")
        print(f"Train-Val Gap: {gap:.4f}")

    acc100 = results[1.0]["val_acc"]
    acc5 = results[0.05]["val_acc"]

    delta = (acc100 - acc5) / acc100

    print("\n==============================")
    print("FINAL RESULTS")
    print("==============================")

    for pct in results:

        print(f"\nData {int(pct*100)}%")

        print(f"Train Accuracy: {results[pct]['train_acc']:.4f}")
        print(f"Val Accuracy: {results[pct]['val_acc']:.4f}")
        print(f"Gap: {results[pct]['gap']:.4f}")

    print("\nRelative Performance Drop Δ")
    print(delta)

if __name__ == "__main__":
    main()
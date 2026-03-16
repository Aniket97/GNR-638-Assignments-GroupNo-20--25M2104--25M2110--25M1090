import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split

import matplotlib.pyplot as plt
import numpy as np

# config
DATASET_PATH = "datasets"
INPUT_SIZE = 224

BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3
NUM_WORKERS = 0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])


print("Loading dataset...")

dataset = ImageFolder(DATASET_PATH, transform=transform)

print("Dataset loaded:", len(dataset))

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

NUM_CLASSES = len(dataset.classes)


def load_resnet():

    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, NUM_CLASSES)

    return model



def linear_probe(model):

    for p in model.parameters():
        p.requires_grad = False

    for p in model.fc.parameters():
        p.requires_grad = True


def last_block_ft(model):

    for p in model.parameters():
        p.requires_grad = False

    for p in model.layer4.parameters():
        p.requires_grad = True

    for p in model.fc.parameters():
        p.requires_grad = True


def full_ft(model):

    for p in model.parameters():
        p.requires_grad = True


def selective_20(model):

    params = list(model.named_parameters())

    total = len(params)
    k = int(total * 0.2)

    for name, param in params[:-k]:
        param.requires_grad = False

    for name, param in params[-k:]:
        param.requires_grad = True


def train_model(model):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR
    )

    train_acc_history = []
    val_acc_history = []
    loss_history = []

    gradient_norms = {}

    for epoch in range(EPOCHS):

        model.train()

        train_correct = 0
        train_total = 0
        total_loss = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            for name, param in model.named_parameters():

                if param.grad is not None:
                    gradient_norms[name] = param.grad.norm().item()

            optimizer.step()

            total_loss += loss.item()

            _, predicted = torch.max(outputs,1)

            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        train_acc = 100 * train_correct / train_total
        train_loss = total_loss / len(train_loader)

        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                _, predicted = torch.max(outputs,1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_acc = 100 * correct / total

        train_acc_history.append(train_acc)
        val_acc_history.append(val_acc)
        loss_history.append(train_loss)

        print(
            f"Epoch {epoch+1}/{EPOCHS} "
            f"Train Loss {train_loss:.4f} "
            f"Train Acc {train_acc:.2f}% "
            f"Val Acc {val_acc:.2f}%"
        )

    return train_acc_history, val_acc_history, loss_history, gradient_norms


if __name__ == '__main__':

    strategies = {
        "Linear Probe": linear_probe,
        "Last Block FT": last_block_ft,
        "Full FT": full_ft,
        "Selective 20%": selective_20
    }

    results = {}
    percent_unfrozen = []
    final_acc = []

    for name, strategy in strategies.items():

        print("\n=============================")
        print("Running:", name)
        print("=============================")

        model = load_resnet()

        strategy(model)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        percent = 100 * trainable_params / total_params

        percent_unfrozen.append(percent)

        print(f"Unfrozen parameters: {percent:.2f}%")

        train_acc, val_acc, loss, grads = train_model(model)

        final_acc.append(val_acc[-1])

        results[name] = {
            "train_acc": train_acc,
            "val_acc": val_acc,
            "loss": loss,
            "grad_norms": grads,
            "percent_unfrozen": percent
        }


    plt.figure()

    plt.scatter(percent_unfrozen, final_acc)

    for i, name in enumerate(strategies.keys()):
        plt.text(percent_unfrozen[i], final_acc[i], name)

    plt.xlabel("% Unfrozen Parameters")
    plt.ylabel("Validation Accuracy")
    plt.title("Resnet50 Accuracy vs Unfrozen Parameters")

    plt.show()
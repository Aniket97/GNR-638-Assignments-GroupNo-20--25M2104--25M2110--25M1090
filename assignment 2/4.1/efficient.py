import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.manifold import TSNE


# config
DATASET_PATH = "datasets"
BATCH_SIZE = 32
NUM_WORKERS = 0
EPOCHS = 20

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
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

# model: EfficientNet-B0 Linear Probe

model = models.efficientnet_b0(weights="IMAGENET1K_V1")

for param in model.parameters():
    param.requires_grad = False

model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier[1].parameters(), lr=1e-3)

train_acc_history = []
val_acc_history = []

for epoch in range(EPOCHS):


    model.train()

    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        _, preds = torch.max(outputs, 1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_acc = correct / total
    train_acc_history.append(train_acc)


    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, preds = torch.max(outputs,1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_acc = correct / total
    val_acc_history.append(val_acc)

    print(f"Epoch {epoch+1}/{EPOCHS}  Train Acc: {train_acc:.4f}  Val Acc: {val_acc:.4f}")

plt.figure()

plt.plot(train_acc_history, label="Train Accuracy")
plt.plot(val_acc_history, label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("EfficientNet-B0 Linear Probe Accuracy")

plt.legend()

plt.savefig("accuracy_curve_efficientnetb0.png", dpi=300)

plt.show()

y_true = []
y_pred = []

model.eval()

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(images)

        _, preds = torch.max(outputs,1)

        y_true.extend(labels.numpy())
        y_pred.extend(preds.cpu().numpy())

cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=dataset.classes
)

plt.figure(figsize=(8,8))

disp.plot(cmap="Blues")

plt.title("Confusion Matrix (EfficientNet-B0)")

plt.savefig("confusion_matrix_efficientnetb0.png", dpi=300)

plt.show()

features = []
labels_list = []

feature_extractor = model.features
feature_extractor.eval()

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        feats = feature_extractor(images)

        feats = torch.nn.functional.adaptive_avg_pool2d(feats,(1,1))
        feats = feats.view(feats.size(0), -1)

        features.append(feats.cpu())
        labels_list.append(labels)

features = torch.cat(features).numpy()
labels_list = torch.cat(labels_list).numpy()

tsne = TSNE(n_components=2, random_state=42)

embedding = tsne.fit_transform(features)

plt.figure()

plt.scatter(
    embedding[:,0],
    embedding[:,1],
    c=labels_list
)

plt.title("t-SNE Feature Embedding (EfficientNet-B0)")

plt.savefig("tsne_efficientnetb0.png", dpi=300)

plt.show()

print("Graphs saved:")
print("accuracy_curve_efficientnetb0.png")
print("confusion_matrix_efficientnetb0.png")
print("tsne_efficientnetb0.png")
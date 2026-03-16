"""Model loader utilities."""
import torch
from pathlib import Path
import torch.nn as nn
import torchvision.models as models
from torchvision.models import (
    ResNet50_Weights, ResNet18_Weights, ResNet101_Weights,
    VGG16_Weights, DenseNet121_Weights, EfficientNet_B0_Weights
)

def load_model(model_name: str, num_classes: int, pretrained: bool = True, device: str = "cuda"):

    if model_name == "resnet50":
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        feature_dim = model.fc.in_features
        model.fc = nn.Linear(feature_dim, num_classes)

    elif model_name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        feature_dim = model.fc.in_features
        model.fc = nn.Linear(feature_dim, num_classes)

    elif model_name == "resnet101":
        weights = ResNet101_Weights.DEFAULT if pretrained else None
        model = models.resnet101(weights=weights)
        feature_dim = model.fc.in_features
        model.fc = nn.Linear(feature_dim, num_classes)

    elif model_name == "vgg16":
        weights = VGG16_Weights.DEFAULT if pretrained else None
        model = models.vgg16(weights=weights)
        feature_dim = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(feature_dim, num_classes)

    elif model_name == "densenet121":
        weights = DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        feature_dim = model.classifier.in_features
        model.classifier = nn.Linear(feature_dim, num_classes)

    elif model_name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        feature_dim = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(feature_dim, num_classes)

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    model = model.to(device)
    return model, feature_dim


def save_checkpoint(model, optimizer, epoch, save_path):
    """Save model checkpoint
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }
    
    torch.save(checkpoint, save_path)


def load_checkpoint(model, optimizer, checkpoint_path, device):
    """Load model checkpoint
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    
    return model, optimizer, epoch


def freeze_backbone(model, model_name: str, num_layers_to_finetune: int = 1):
    """Freeze backbone and keep only last layers trainable
    """
    trainable_params_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    if "resnet" in model_name:
        layers = list(model.children())
        for layer in layers[:-2]:
            for param in layer.parameters():
                param.requires_grad = False
        
        if num_layers_to_finetune >= 1:
            for param in model.layer4.parameters():
                param.requires_grad = True
        if num_layers_to_finetune >= 2:
            for param in model.layer3.parameters():
                param.requires_grad = True
        if num_layers_to_finetune >= 3:
            for param in model.layer2.parameters():
                param.requires_grad = True
    
    elif "vgg" in model_name:
        for param in model.features.parameters():
            param.requires_grad = False
    
    elif "densenet" in model_name:
        for param in model.features.parameters():
            param.requires_grad = False
    
    for param in model.fc.parameters():
        param.requires_grad = True
    
    trainable_params_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Frozen backbone: {trainable_params_before} -> {trainable_params_after} trainable params")
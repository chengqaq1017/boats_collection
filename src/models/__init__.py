from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from ..config import CLASS_TO_IDX
from .custom_cnn import CustomCNN

MODELS = ("custom_cnn", "resnet18")


def build_model(name, pretrained=False):
    """Return logits [batch, classes]. Loading checkpoints never requires network access."""
    classes = len(CLASS_TO_IDX)
    if name == "custom_cnn" and not pretrained:
        return CustomCNN(classes)
    if name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights, progress=False)
        model.fc = nn.Linear(model.fc.in_features, classes)
        return model
    raise ValueError(f"Unsupported model/weights: {name}, pretrained={pretrained}")

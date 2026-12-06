"""Reusable inference adapter for the PlantVillage ResNet-50 checkpoint.

The returned scores are ordinary softmax scores and are not probability-calibrated.
"""

from pathlib import Path
from typing import Union

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet50
from torchvision.transforms import InterpolationMode


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "dataset"
    / "PlantVillage"
    / "results"
    / "resnet50_layer4_finetune"
    / "resnet50_layer4_best.pt"
)


class ResNet50Predictor:
    """Load the fine-tuned model once, then predict one image at a time."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT,
        device: Union[str, torch.device, None] = None,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_ROOT / checkpoint_path
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"ResNet-50 checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        self.class_to_idx = {
            name: int(index)
            for name, index in checkpoint["class_to_idx"].items()
        }
        self.idx_to_class = {
            index: name for name, index in self.class_to_idx.items()
        }
        self.classes = [
            self.idx_to_class[index]
            for index in range(len(self.idx_to_class))
        ]

        network = resnet50(weights=None)
        self.model = nn.Module()
        self.model.backbone = nn.Sequential(*list(network.children())[:-1])
        self.model.classifier = nn.Linear(
            network.fc.in_features,
            len(self.classes),
        )
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.to(self.device).eval()

        self.transform = transforms.Compose([
            transforms.Resize(
                256,
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ])

    @staticmethod
    def _open_rgb(image: Union[str, Path, Image.Image]) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        with Image.open(image) as opened:
            return opened.convert("RGB")

    @staticmethod
    def _display_label(class_name: str) -> str:
        plant, condition = class_name.split("___", maxsplit=1)
        plant = plant.replace("_", " ").strip()
        condition = condition.replace("_", " ").strip()
        return f"{plant} - {condition}"

    @torch.inference_mode()
    def predict(
        self,
        image: Union[str, Path, Image.Image],
        top_k: int = 3,
    ) -> dict:
        """Predict a class and return the top-k uncalibrated softmax scores."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        rgb_image = self._open_rgb(image)
        batch = self.transform(rgb_image).unsqueeze(0).to(self.device)
        logits = self.model.classifier(self.model.backbone(batch).flatten(1))
        scores = logits.softmax(dim=1)[0]
        count = min(top_k, len(self.classes))
        values, indices = scores.topk(count)

        alternatives = []
        for score, index in zip(values.tolist(), indices.tolist()):
            class_name = self.idx_to_class[index]
            alternatives.append({
                "class_name": class_name,
                "display_label": self._display_label(class_name),
                "score": float(score),
            })

        best = alternatives[0]
        return {
            "predicted_class": best["class_name"],
            "display_label": best["display_label"],
            "score": best["score"],
            "score_type": "uncalibrated_softmax",
            "top_k": alternatives,
        }

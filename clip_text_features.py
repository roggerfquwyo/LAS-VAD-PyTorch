"""Generate one CLIP text embedding per UCF-Crime category.

Encode category names and attributes separately, then concatenate embeddings.

Requires: pip install torch transformers
"""
from __future__ import annotations


import torch
import torch.nn.functional as F
from torch import nn
from transformers import CLIPModel, CLIPProcessor


class CLIPTextFeatures(nn.Module):
    """Output Xtext with shape [number_of_categories, CLIP_projection_dim]."""

    def __init__(self, device, categories, attributes):
        super().__init__()
        self.device = torch.device(device)
        self.categories = list(categories)
        if not self.categories:
            raise ValueError("categories must not be empty")
        if len(set(self.categories)) != len(self.categories):
            raise ValueError("categories must be unique")
        if isinstance(attributes, dict):
            missing = [category for category in self.categories if category not in attributes]
            if missing:
                raise ValueError(f"Missing attributes for categories: {missing}")
            self.attributes = [attributes[category] for category in self.categories]
        else:
            self.attributes = list(attributes)
            if len(self.attributes) != len(self.categories):
                raise ValueError("attributes must have one entry per category")
        if not all(isinstance(a, str) and a.strip() for a in self.attributes):
            raise ValueError("Each category must have a nonempty attribute description")

        model_name = "openai/clip-vit-base-patch16"
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        # Fixed CLIP text encoder: no trainable parameters in this block.
        self.model.requires_grad_(False)

    def forward(self):
        """Return L2-normalized category embeddings [C+1, 1024]."""
        descriptions = [
            category
            for category, attributes in zip(self.categories, self.attributes)
        ]
        descriptions += self.attributes
        inputs = self.processor(
            text=descriptions,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            text_outputs = self.model.text_model(**inputs)
            pooled = text_outputs.pooler_output
            features = self.model.text_projection(pooled)
            lang, aux = features.float().chunk(2, dim=0)
            return torch.cat((lang, aux), dim=-1)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # UCF-Crime's 13 anomaly categories, plus Normal.
    categories = [
        "Abuse", "Arrest", "Arson", "Assault", "Burglary",
        "Explosion", "Fighting", "RoadAccidents", "Robbery",
        "Shooting", "Shoplifting", "Stealing", "Vandalism", "Normal",
    ]

    # Illustrative descriptions written for this example, not official UCF-Crime labels.
    attributes = {
        "Abuse": "A person mistreats or physically intimidates another person, causing distress.",
        "Arrest": "Police officers detain and restrain a person, possibly using handcuffs.",
        "Arson": "A person deliberately starts a fire; flames and smoke spread through the scene.",
        "Assault": "A person physically attacks another person with punches, kicks, or force.",
        "Burglary": "A person unlawfully enters a building or restricted property, possibly forcing a door or window.",
        "Explosion": "A sudden blast with bright flashes, flames, thick smoke, and flying debris.",
        "Fighting": "Two or more people exchange punches, kicks, or other aggressive physical actions.",
        "RoadAccidents": "Vehicles collide, skid, overturn, or crash on a road, possibly with debris.",
        "Robbery": "A person threatens or uses force to take belongings from another person.",
        "Shooting": "A person fires a gun, possibly with muzzle flashes and people seeking cover.",
        "Shoplifting": "A person conceals merchandise or leaves a store without paying for goods.",
        "Stealing": "A person takes another person's property without permission, possibly discreetly.",
        "Vandalism": "A person intentionally damages property, breaks objects, or defaces surfaces.",
        "Normal": "Ordinary daily activities, people walking or talking, and a calm scene without unusual events.",
    }

    model = CLIPTextFeatures(device=device, categories=categories, attributes=attributes)
    model.eval()
    Xtext = model()

    print("Device:", device)
    print("Categories:", len(categories))
    print("Xtext shape:", tuple(Xtext.shape))
    print("First category:", categories[0])
    print("First description:", f"{categories[0]}: {attributes[categories[0]]}")
    assert Xtext.shape == (14, 1024)
    assert torch.isfinite(Xtext).all()
    print("Test passed")


if __name__ == "__main__":
    main()

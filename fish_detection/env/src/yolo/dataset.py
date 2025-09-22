import os
import json
from PIL import Image
import torch
from torch.utils.data import Dataset, Subset
import numpy as np
from pycocotools.coco import COCO
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt
import random
import os
import random
from pathlib import Path
import pandas as pd

def generate_yolo_subset(
    image_dir: Path,
    label_dir: Path,
    output_dir: Path,
    k: int,
    seed: int,
    force: bool = False
):
    random.seed(seed)
    if (output_dir / "images").exists() and not force:
        print(f"Subset already exists at {output_dir}, skipping.")
        return
    # Make sure output directories exist

    image_out = output_dir / "images"
    label_out = output_dir / "labels"
    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)

    all_images = sorted(image_dir.glob("*.jpg"))  # Or .png depending on format
    selected = random.sample(all_images, k)

    for img_path in selected:
        label_path = label_dir / (img_path.stem + ".txt")
        assert label_path.exists(), f"Missing label for {img_path}"

        # Create symlinks
        os.symlink(img_path.resolve(), image_out / img_path.name)
        os.symlink(label_path.resolve(), label_out / label_path.name)


def get_label_distribution(dataset_path: Path):
    records = []
    
    for file_name in os.listdir(dataset_path / "labels"):
        if file_name.endswith(".txt"):
            file_path = dataset_path / "labels" / file_name
            image_id = os.path.splitext(file_name)[0]
            with open(file_path, 'r') as f:
                for line in f:
                    if line.strip() == "":
                        continue
                    parts = line.strip().split()
                    label = int(parts[0])
                    x1, y1, x2, y2 = map(float, parts[1:])
                    records.append({
                        "image_id": image_id,
                        "label": label,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2
                    })

    df = pd.DataFrame(records)

    # Count label distribution
    label_counts = df["label"].value_counts().sort_index().reset_index()
    label_counts.columns = ["label", "count"]

    print("Label Distribution:")
    print(label_counts)


def write_subset_yaml(original_yaml_path, new_yaml_path, subset_train_dir):
    # Ensure the parent directory exists
    os.makedirs(Path(new_yaml_path).parent, exist_ok=True)
    with open(original_yaml_path) as f:
        lines = f.readlines()

    with open(new_yaml_path, "w") as f:
        for line in lines:
            if line.strip().startswith("train:"):
                f.write(f"train: {subset_train_dir}/images\n")
            elif line.strip().startswith("val:"):
                f.write(f"val: {original_yaml_path.parent}/valid/images\n")
            elif line.strip().startswith("test:"):
                f.write(f"test: {original_yaml_path.parent}/test/images\n")
            else:
                f.write(line)

def count_images(image_dir: str, exts=(".jpg", ".jpeg", ".png")):
    image_dir = Path(image_dir)
    count = sum(1 for f in image_dir.iterdir() if f.suffix.lower() in exts)
    print(f"Found {count} image(s) in {image_dir}")
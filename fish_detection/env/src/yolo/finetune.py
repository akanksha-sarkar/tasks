from torch.utils.data import DataLoader
import torch.nn.functional as F
from src.dataset import collate_fn
from ultralytics import YOLO
from pathlib import Path
from src.yolo.dataset import generate_yolo_subset, write_subset_yaml, count_images, get_label_distribution
import os
import shutil
class YOLO_Finetuner(YOLO):
    @staticmethod
    def get_base_model(model_name="yolo11l.pt", save_dir="detection/modelbank/yolo/base") -> YOLO:
        """
        Get a base YOLO model.
        Args:
            model_name: str
                The name of the base YOLO model to get.
            save_dir: str
                The directory to save the base YOLO model to.
        Returns:
            model_path: str
                The path to the base YOLO model.
        """
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, model_name)
        if not os.path.exists(model_path):
            print(f"[INFO] Downloading model {model_name} to {model_path}")
            model = YOLO(model_name)  # Downloads to cache
            source_path = model.ckpt_path
            shutil.copy(source_path, model_path)
        else:
            print(f"[INFO] Model already exists at {model_path}")
        return model_path
    
    @staticmethod
    def finetune(base_model_path: str, 
                 data_path: str, 
                 name: str = "train",
                 **kwargs):
        """
        Finetune a base YOLO model.
        Args:
            base_model_path: str
                The path to the base YOLO model to finetune.
            data_path: str  
                The path to the data to finetune on.
            name: str
                The name of the finetuned model.
            **kwargs: dict
                Additional arguments to pass to the YOLO.train() method.
        Returns:
            model_path: str
                The path to the finetuned model.
        """
        model_name = name.split("/")[-1]
        base_model = YOLO(base_model_path)
        base_model.train(
            data=str(data_path / "data.yaml"),
            name=model_name,  
            project="detection/modelbank/yolo/finetune",
            device="cuda",
            **kwargs)
        return Path("detection/modelbank/yolo/finetune") / model_name / "weights" / "best.pt"

    @staticmethod
    def get_subset(data_path: str, k: int, seed: int):
        subset_path = Path(data_path) / f"subset/train/seed{seed}/k{k}"
        if not subset_path.exists():
            generate_yolo_subset(
                image_dir=Path(data_path) / "images",
                label_dir=Path(data_path) / "labels",
                output_dir=subset_path,
                k=k,
                seed=seed
            )
            count_images(subset_path / "images")
            write_subset_yaml(
                original_yaml_path=Path(data_path) / "data.yaml",
                new_yaml_path=subset_path / "data.yaml",
                subset_train_dir=subset_path
            )
        #print(get_label_distribution(subset_path))
        return subset_path
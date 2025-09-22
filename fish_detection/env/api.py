import torch
from src.yolo.predict import YOLO_Predictor
from src.yolo.finetune import YOLO_Finetuner
from typing import List, Dict, Tuple
import time
import os
import random
from torchvision.transforms.functional import crop, resize
from ultralytics.engine.results import Results, Boxes

class ObjectDetectorAPI():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    @staticmethod
    def load_base_yolo_model(base_model_name: str):
        """
        Load a base YOLO model.
        Args:
            base_model_name: str
                The name of the base YOLO model to load, ["yolo11l.pt", "yolo11m.pt", "yolo11n.pt", "yolo11s.pt", "yolo11x.pt, "yolov8n.pt"]
        Returns:
            model_path: str
                The path to the base YOLO model.
        """
        try:
            if base_model_name not in ["yolo11l.pt", "yolo11m.pt", "yolo11n.pt", "yolo11s.pt", "yolo11x.pt", "yolov8n.pt"]:
                raise ValueError(f"Invalid base model name: {base_model_name}. Must be one of: yolo11l.pt, yolo11m.pt, yolo11n.pt, yolo11s.pt, yolo11x.pt, yolov8n.pt")
            model_path = YOLO_Finetuner.get_base_model(base_model_name)
            return model_path
        except Exception as e:
            print(f"Error loading base YOLO model: {e}.")
    
    @staticmethod
    def yolo_predict(model_name: str, image_tensor: torch.Tensor, imgsz: int = 1024, conf_threshold: float = 0.1, iou_threshold: float = 0.4) -> List[Results]:
        """
        Predict objects in an image using a YOLO model path.
        Args:
            model_name: str
                The path to the YOLO model to use for prediction.
            image_tensor: torch.Tensor
                The image tensor to predict on.
            imgsz: int
                The size of the image to predict on.
            conf_threshold: float
                The confidence threshold to use for prediction.
            iou_threshold: float
                The IoU threshold to use for prediction.
        Returns:
            preds: List[Result]
                The predictions in YOLO format.
                Results objects have the following attributes:
                Attribute	Type	Description
                orig_img	np.ndarray	The original image as a numpy array.
                orig_shape	tuple	The original image shape in (height, width) format.
                boxes	Boxes, optional	A Boxes object containing the detection bounding boxes.
                masks	Masks, optional	A Masks object containing the detection masks.
                probs	Probs, optional	A Probs object containing probabilities of each class for classification task.
                keypoints	Keypoints, optional	A Keypoints object containing detected keypoints for each object.
                obb	OBB, optional	An OBB object containing oriented bounding boxes.
                speed	dict	A dictionary of preprocess, inference, and postprocess speeds in milliseconds per image.
                names	dict	A dictionary mapping class indices to class names.
                path	str	The path to the image file.
                save_dir	str, optional	Directory to save results.
        """
        yolo_predictor = YOLO_Predictor(model_name)
        return yolo_predictor.yolo_tensor_prediction(image_tensor, imgsz=imgsz, conf=conf_threshold, iou=iou_threshold)
        
    
    @staticmethod
    def yolo_preds_to_coco(preds: List[dict], image_ids: List[int], yolo_idx_to_coco_cat_id: Dict[int, int]) -> List[dict]:
        """
        Convert YOLO predictions to COCO format.
        """
        return YOLO_Predictor.yolo_preds_to_coco(preds, image_ids, yolo_idx_to_coco_cat_id)
    
    @staticmethod
    def yolo_finetune(base_model_name: str, 
                      data_path: str, 
                      epochs: int = 100, 
                      batch: int = 16, 
                      imgsz: int = 1024, 
                      workers: int = 8,
                      rect: bool = False,
                      cos_lr: bool = False,
                      close_mosaic: int = 10,
                      fraction: float = 1.0,
                      freeze: int = None,
                      multi_scale: bool = False,
                      overlap_mask: bool = True,
                      mask_ratio: int = 4,
                      dropout: float = 0.3,
                      lr0: float = 0.01,
                      lrf: float = 0.01,
                      momentum: float = 0.937,
                      weight_decay: float = 0.0005,
                      warmup_epochs: int = 3.0,
                      warmup_momentum: float = 0.8,
                      warmup_bias_lr: float = 0.1,
                      box: float = 7.5,
                      cls: float = 0.5,
                      dfl: float = 1.5,
                      hsv_h: float = 0.015,
                      hsv_s: float = 0.7,
                      hsv_v: float = 0.4,
                      degrees: float = 0.0,
                      translate: float = 0.1,
                      scale: float = 0.5,
                      shear: float = 0.0,
                      perspective: float = 0.0,
                      flipud: float = 0.0,
                      fliplr: float = 0.5,
                      bgr: float = 0.0,
                      mosaic: float = 1.0,
                      mixup: float = 0.0,
                      cutmix: float = 0.0,
                      copy_paste: float = 0.0,
                      copy_paste_mode: str = "flip",
                      auto_augment: str = "randaugment",
                      erasing: float = 0.4,
                      ):
        """
        Finetune a base YOLO model.
        Args:
            base_model_name: str
                The name of the base YOLO model to finetune.
            data_path: str
                The path to the dataset to finetune on.
            epochs: int
                The number of epochs to finetune for.
            imgsz: int
                The size of the images to finetune on.
            batch: int
                The batch size to finetune on.
        Returns:
            model_path: str
                The path to the finetuned YOLO model.
        """
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        name = f"{base_model_name}-finetuned-{timestamp}"
        kwargs = {
            "epochs": epochs,
            "batch": batch,
            "imgsz": imgsz,
            "workers": workers,
            "rect": rect,
            "cos_lr": cos_lr,
            "close_mosaic": close_mosaic,
            "fraction": fraction,
            "freeze": freeze,
            "multi_scale": multi_scale,
            "overlap_mask": overlap_mask,
            "mask_ratio": mask_ratio,
            "dropout": dropout,
            "lr0": lr0,
            "lrf": lrf,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "warmup_epochs": warmup_epochs,
            "warmup_momentum": warmup_momentum,
            "warmup_bias_lr": warmup_bias_lr,
            "box": box,
            "cls": cls,
            "dfl": dfl,
            "hsv_h": hsv_h,
            "hsv_s": hsv_s,
            "hsv_v": hsv_v,
            "degrees": degrees,
            "translate": translate,
            "scale": scale,
            "shear": shear,
            "perspective": perspective,
            "flipud": flipud,
            "fliplr": fliplr,
            "bgr": bgr,
            "mosaic": mosaic,
            "mixup": mixup,
            "cutmix": cutmix,
            "copy_paste": copy_paste,
            "copy_paste_mode": copy_paste_mode,
            "auto_augment": auto_augment,
            "erasing": erasing,
        }   
        finetuned_model_path = YOLO_Finetuner.finetune(base_model_name, data_path, name=name, **kwargs)
        return finetuned_model_path
    
    @staticmethod
    def yolo_get_dataset(data_k, data_seed):
        """
        Get the dataset path.
        """
        data_path = "/share/j_sun/ethan/wildfin-yolo-format"
        return YOLO_Finetuner.get_subset(data_path, data_k, data_seed)


    
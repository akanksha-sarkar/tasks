from api import ObjectDetectorAPI
from src.dataset import collate_fn
from torch.utils.data import DataLoader

DATA_K = 1700
DATA_SEED = 42
""" Object Detection Finetuning"""
def finetune(train_dataset_path, valid_dataset, mapping=None):
    """
    Object Detection Finetuning
    Expected Input:
        - train_dataset_path: A path to the training dataset (used with yolo_finetune function).
        - valid_dataset: A PyTorch dataset object containing the VALIDATION DATASET.
        - mapping: (Optional) A mapping for class IDs.
        The training data is accessed via the train_dataset_path argument.
    Expected Output:
        - COCO format predictions:  A list of dictionaries, where each dictionary represents a detection
                                   and contains information like image_id, category_id, bbox, and score.
    Evaluation Metrics:
    """
    dataloader = DataLoader(valid_dataset, batch_size=16, shuffle=False, collate_fn=collate_fn)
    batch_preds = []
    all_image_ids = []
    base_model_name = ObjectDetectorAPI.load_base_yolo_model("yolo11l.pt") # load base model    
    model_name = ObjectDetectorAPI.yolo_finetune(base_model_name, train_dataset_path, epochs=1, imgsz=480, batch=16)
    for images, targets, image_ids, masks in dataloader:
        preds = ObjectDetectorAPI.yolo_predict(model_name, images, imgsz=480, conf_threshold=0.1, iou_threshold=0.4)
        batch_preds.extend(preds)
        all_image_ids.extend(image_ids)
    return ObjectDetectorAPI.yolo_preds_to_coco(batch_preds, all_image_ids, mapping)

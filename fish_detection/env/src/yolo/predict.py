from torch.utils.data import DataLoader
import torch.nn.functional as F
from src.dataset import collate_fn
from ultralytics import YOLO

class YOLO_Predictor():
    
    def __init__(self, model_path: str = "yolov8n.pt"):
        self.model = YOLO(model_path)
        
    def yolo_tensor_prediction(self, image, imgsz=1024, conf=0.25, iou=0.5, agnostic_nms=True, verbose=False):
        if image.ndim == 3:
            image = image.unsqueeze(0)
        B, C, H, W = image.shape
        image = F.interpolate(image, size=(imgsz, imgsz), mode="bilinear", align_corners=False)
        preds = self.model.predict(image, imgsz=imgsz, conf=conf, iou=iou, agnostic_nms=agnostic_nms, verbose=verbose)

        def scale_boxes_xyxy(boxes, orig_size, new_size):
            scale_x = orig_size[1] / new_size[1]
            scale_y = orig_size[0] / new_size[0]
            boxes[:, [0, 2]] *= scale_x
            boxes[:, [1, 3]] *= scale_y
            return boxes

        if verbose:
            print(f"Original image shape: {(B, C, H, W)}")
            print(f"Resized image shape: {image.shape}")
            print(f"Number of preds: {len(preds)}")

        for pred in preds:
            boxes = pred.boxes.data.clone()
            boxes[:, :4] = scale_boxes_xyxy(boxes[:, :4], (H, W), (imgsz, imgsz))
            pred.boxes.data = boxes

        return preds

    # def predict_dataset(self, dataset, imgsz=1024, conf=0.25, iou=0.5, agnostic_nms=True, yolo_idx_to_coco_cat_id=None):
    #     print("Loading dataset...")
    #     dataloader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_fn)
    #     print("Predicting...")
    #     batch_preds = []
    #     all_image_ids = []
    #     for images, targets, image_ids, masks in dataloader:
    #         preds = self.yolo_tensor_prediction(images, imgsz=1024, conf=0.25, iou=0.5, agnostic_nms=True)
    #         batch_preds.extend(preds)
    #         all_image_ids.extend(image_ids)
    #     return self.yolo_preds_to_coco(batch_preds, all_image_ids, yolo_idx_to_coco_cat_id)
    @staticmethod
    def yolo_preds_to_coco(preds, image_ids, yolo_idx_to_coco_cat_id):
        coco_results = []
        for img_id, pred in zip(image_ids, preds):
            for box, score, label in zip(pred.boxes.xyxy, pred.boxes.conf, pred.boxes.cls):
                x1, y1, x2, y2 = box.tolist()
                coco_results.append({
                    "image_id": int(img_id),
                    "category_id": yolo_idx_to_coco_cat_id[int(label)],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(score)
                })
        return coco_results
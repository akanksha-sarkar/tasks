import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from pycocotools.coco import COCO
import torchvision.transforms.functional as TF

class ObjectDetectionDataset(Dataset):
    def __init__(self, root_dir, label_json_name=None, use_mask=False, transform=None):
        self.root_dir = root_dir
        if label_json_name is None:
            label_json_name = [f for f in os.listdir(root_dir) if f.endswith(".json")][0]
        if use_mask:
            self.mask_dir = os.path.join(root_dir, "labelmask")
        else:
            self.mask_dir = None
        self.coco = COCO(os.path.join(root_dir, label_json_name))
        self.img_ids = self.coco.getImgIds()
        self.transform = transform

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.root_dir, img_info['file_name'])
        image = Image.open(img_path).convert("RGB")

        if self.mask_dir is not None:
            mask_path = os.path.join(self.mask_dir, os.path.basename(img_info['file_name']))
            try:
                mask = Image.open(mask_path).convert("L")
            except:
                print(f"Mask not found for image {img_path}")
                mask = Image.new("L", image.size, 1)
            mask = TF.to_tensor(mask)  # shape: [1, H, W]
        else:
            mask = torch.ones((1, *image.size[::-1]))  # Dummy mask if not used

        image = TF.to_tensor(image)  # shape: [3, H, W]

        # Get annotations
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        target = {}
        bboxes = []
        category_ids = torch.tensor([ann['category_id'] for ann in anns])
        bboxes = [torch.tensor(ann['bbox'], dtype=torch.float32) for ann in anns]
        bboxes = torch.stack(bboxes) if bboxes else torch.zeros((0, 4))
        target['boxes'] = bboxes
        target['class_labels'] = category_ids
        return image, target, img_id, mask

# def collate_fn(batch):
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     images = []
#     targets = []
#     img_ids = []
#     masks = []

#     for sample in batch:
#         image, target, img_id, mask = sample
#         images.append(image)  # shape: [3, H, W]
#         targets.append(target)   # shape: [N, 4], N varies per image
#         img_ids.append(img_id)
#         masks.append(mask)    # shape: [1, H, W] if used
#     images = torch.stack(images).to(device)
#     masks = torch.stack(masks).to(device)

#     return images, targets, img_ids, masks, 

def collate_fn(batch): 
    images, targets, img_ids, masks = [], [], [], []

    for image, target, img_id, mask in batch:
        images.append(image)        # [3,H,W] CPU tensor
        targets.append(target)      # list of variable-size tensors is fine
        img_ids.append(img_id)
        masks.append(mask)          # e.g., [1,H,W] CPU tensor (or None)

    images = torch.stack(images)    # still on CPU
    masks  = torch.stack(masks) if masks[0] is not None else None
    return images, targets, img_ids, masks
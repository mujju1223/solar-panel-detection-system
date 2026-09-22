"""
Training Script for Mask R-CNN Solar Panel Segmentation
"""

import os
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.transforms import functional as F
from PIL import Image
import json
import pycocotools.mask as mask_util
from engine import train_one_epoch, evaluate
import utils

class SolarDataset(torch.utils.data.Dataset):
    def __init__(self, root, annotations_file, transforms):
        self.root = root
        self.transforms = transforms
        
        # Load COCO format annotations
        from pycocotools.coco import COCO
        self.coco = COCO(os.path.join(root, annotations_file))
        
        # Get list of image IDs from COCO
        self.ids = list(sorted(self.coco.imgs.keys()))

    def __getitem__(self, idx):
        # Load image via COCO ID
        img_id = self.ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        
        # Load matching annotations
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        img_path = os.path.join(self.root, "images", img_info["file_name"])
        img = Image.open(img_path).convert("RGB")
        
        # Determine masks from PyCOCOTools
        masks = []
        boxes = []
        for ann in anns:
            # Convert polygon to binary mask
            mask = self.coco.annToMask(ann)
            masks.append(mask)
            
            # Use pre-calculated COCO bounding box [x, y, width, height] -> [xmin, ymin, xmax, ymax]
            bbox = ann['bbox']
            xmin = bbox[0]
            ymin = bbox[1]
            xmax = xmin + bbox[2]
            ymax = ymin + bbox[3]
            boxes.append([xmin, ymin, xmax, ymax])
            
        if len(masks) == 0:
            # Handle negative samples with no solar panels
            masks = torch.zeros((0, img.size[1], img.size[0]), dtype=torch.uint8)
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            area = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            masks = torch.as_tensor(np.array(masks), dtype=torch.uint8)
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            num_objs = len(masks)
            labels = torch.ones((num_objs,), dtype=torch.int64) # Class 1 (solar_panel)
            area = torch.as_tensor([ann['area'] for ann in anns], dtype=torch.float32)
            iscrowd = torch.as_tensor([ann['iscrowd'] for ann in anns], dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["masks"] = masks
        target["image_id"] = torch.tensor([img_id])
        target["area"] = area
        target["iscrowd"] = iscrowd

        if self.transforms:
            img, target = self.transforms(img, target)

        return img, target

    def __len__(self):
        return len(self.ids)

def get_model_instance_segmentation(num_classes):
    # Load a model pre-trained on COCO
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)

    # Get number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    # Replace the pre-trained head with a new one
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # Get number of input features for the mask classifier
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    
    # Replace the mask predictor with a new one
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask,
                                                       hidden_layer,
                                                       num_classes)
    return model

def main():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    # 2 classes: background and solar_panel
    num_classes = 2

    # Provide your COCO-format dataset here
    train_dir = 'data/solar/datasets/train/'
    val_dir = 'data/solar/datasets/val/'
    
    # We don't have get_transform defined in this basic generic file, passing None for now
    # In a full training pipeline you would import or define transforms like T.ToTensor()
    import torchvision.transforms as T
    
    def get_transform():
        # A simple ToTensor transform proxy for PyTorch Mask R-CNN
        def transform(img, target):
            return T.ToTensor()(img), target
        return transform

    dataset = SolarDataset(train_dir, 'train_coco_annotations.json', get_transform())
    dataset_test = SolarDataset(val_dir, 'val_coco_annotations.json', get_transform())

    data_loader = torch.utils.data.DataLoader(
        dataset, batch_size=2, shuffle=True, num_workers=4,
        collate_fn=utils.collate_fn)

    data_loader_test = torch.utils.data.DataLoader(
        dataset_test, batch_size=1, shuffle=False, num_workers=4,
        collate_fn=utils.collate_fn)

    model = get_model_instance_segmentation(num_classes)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005,
                                momentum=0.9, weight_decay=0.0005)
    
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                   step_size=3,
                                                   gamma=0.1)

    num_epochs = 10

    for epoch in range(num_epochs):
        # train for one epoch, printing every 10 iterations
        # (Assuming you have imported train_one_epoch from torchvision references)
        # train_one_epoch(model, optimizer, data_loader, device, epoch, print_freq=10)
        
        lr_scheduler.step()
        
        # evaluate on the test dataset
        # evaluate(model, data_loader_test, device=device)

    print("Training finished, saving weights!")
    torch.save(model.state_dict(), 'models/mask_rcnn_solar.pth')

if __name__ == "__main__":
    # main()
    pass

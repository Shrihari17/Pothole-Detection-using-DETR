Pothole Detection using DETR (Deep Learning Transformer)

This project implements a pothole detection system using a DETR-like (DEtection TRansformer) architecture with a ResNet50 backbone. The system is trained on a COCO-formatted pothole dataset and can detect potholes in images with bounding boxes and class labels.

Features

Backbone: ResNet50 (pretrained on ImageNet)

Transformer: Encoder-decoder architecture for object detection

Queries: 100 learnable object queries

Prediction Head: Each query predicts a bounding box (cxcywh normalized) and a class label

Loss Functions: Cross-Entropy for classification, L1 Loss for bounding box regression

Data Augmentation: Resizing images to 512×512 pixels

Dataset

The dataset should be in COCO format, organized as:

Pothole dataset
├── train
│   ├── images
│   └── _annotations.coco.json
├── valid
│   ├── images
│   └── _annotations.coco.json


Update the DATA_ROOT variable in the code to point to your dataset directory.

Installation

Clone the repository:

git clone <repository-url>
cd pothole-detection-detr


Install dependencies:

pip install torch torchvision matplotlib pillow pycocotools


Optional: Additional dependencies like supervision, pytorch-lightning, timm can also be installed if using enhanced features.

Usage
Training

Set parameters in the configuration section:

BATCH_SIZE: batch size

EPOCHS: number of training epochs

LR: learning rate

DEVICE: GPU/CPU

Run training:

python train.py


The best model checkpoint will be saved as best_detr.pth.

Inference

Load a trained model and perform predictions on validation images:

scores, labels, boxes = predict(model, image_tensor, conf_thresh=0.7)


Visualize predictions:

vis_img = draw_preds(pil_img, scores, labels, boxes)
vis_img.show()

Results

Training/Validation loss curves are plotted for monitoring model performance.

Sample predictions display bounding boxes and class labels on potholes.

Notes

Current implementation is a simplified DETR model for educational purposes.

Hungarian matching is not implemented; the loss uses average query outputs.

For production-level detection, full DETR with Hungarian matching and data augmentation is recommended.

License

MIT License

# DSCI 552 Final Project: Transfer Learning for Image Classification

Seven-class scene classification with frozen ImageNet backbones (ResNet50, ResNet101, EfficientNetB0, VGG16) and a trained dense head.

- `notebook/Zhang_Jingyu_Final_Project.ipynb`: the project notebook
- `data/seg_train`, `data/seg_test`: one folder per class
- `requirements.txt`: Python packages (Python 3.14)

The notebook uses Keras 3 with the PyTorch backend (set in the first code cell), which runs on the Apple-silicon GPU through MPS. Extracted features and the best head weights are cached in `features/` and `checkpoints/` (not tracked by git), so the expensive feature extraction only runs on the first execution.

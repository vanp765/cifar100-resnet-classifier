# CIFAR-100 Image Classifier (Custom ResNet)

A custom ResNet image classifier for 100 classes (CIFAR-100) trained from scratch in PyTorch without pretrained weights or imported architectures, paired with a Gradio web interface for inference on custom images.

## Architecture & Training
- **Model:** Custom ResNet adapted for 32×32 images (`3×3, stride=1` stem without MaxPool, 10 residual blocks `[2, 3, 3, 2]` with channels `96 → 192 → 384 → 768`, `AdaptiveAvgPool2d`, ~28.5M parameters).
- **Augmentations & Regularization:** `RandomCrop(32, padding=4)`, `RandomHorizontalFlip`, `TrivialAugmentWide`, `RandomErasing`, `MixUp` / `CutMix`, `label_smoothing=0.1`.
- **Optimization:** `SGD` (`lr=0.1`, `momentum=0.9`, `weight_decay=5e-4`), `CosineAnnealingLR`, Mixed Precision (`AMP`).
- **Weights format:** Saved in `float16` + `gzip` (~46 MB) for compact storage and fast loading.

## Experiment Results
| Model | Validation Accuracy | Kaggle Score |
|---|---|---|
| Baseline CNN (3 conv layers) | 0.6000 | — |
| Custom ResNet-18 (8 blocks, 200 epochs, 45k train) | 0.8174 | 0.80720 |
| Custom ResNet-18 (1.5× wider, 300 epochs, 45k train) | 0.8378 | 0.81760 |
| Final Custom ResNet (10 blocks, 275 epochs, 50k train) | — | <your_final_score> |

## Project Structure
```text
├── model.py          # Custom ResNet architecture & CIFAR-100 class names
├── app.py            # Gradio web UI & inference pipeline
├── best_model.pt     # Trained model weights (float16 + gzip)
├── requirements.txt  # Python dependencies
└── README.md
```

## Run Locally

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Start the web app:
```bash
python app.py
```

3. Open `http://127.0.0.1:7860` in your browser and upload any image to get Top-5 predictions.
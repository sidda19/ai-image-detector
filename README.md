# AI Image Authenticity Detection System

A deep learning project for detecting AI-generated images from real photographs using convolutional neural networks and transfer learning. The project compares multiple architectures, provides prediction explanations using Grad-CAM, and exposes the trained model through a Flask-based REST API with a simple web interface.

---

## Overview

The increasing availability of AI image generation models has made it difficult to distinguish synthetic images from real photographs. This project investigates different deep learning approaches for binary image classification and evaluates their performance on the CIFAKE dataset.

Three different models were trained and compared:

- Custom CNN
- ResNet18 (Transfer Learning)
- EfficientNet-B0 (Transfer Learning)

The final deployment uses EfficientNet-B0 because it achieved the best balance between accuracy and model size.

---

## Results

| Model | Accuracy | ROC-AUC | Parameters |
|--------|---------:|---------:|-----------:|
| Custom CNN | 94.92% | 0.9902 | 7.4M |
| ResNet18 | 96.06% | 0.9941 | 11.3M |
| **EfficientNet-B0** | **96.19%** | **0.9976** | **5.3M** |

The comparison shows that transfer learning significantly improves performance over training a CNN from scratch. EfficientNet-B0 achieved the highest accuracy while using fewer parameters than ResNet18.

---

## Features

- Comparison of three deep learning architectures
- Transfer learning using pretrained ImageNet weights
- Grad-CAM visualization for model explainability
- Flask REST API for inference
- Simple web interface for image upload
- Error analysis with false positive and false negative inspection
- Modular project structure for training and deployment

---

## Project Structure

```
ai-image-detector/
│
├── api/
│   ├── app.py
│   ├── routes.py
│   └── templates/
│       └── index.html
│
├── src/
│   ├── models/
│   │   ├── baseline_cnn.py
│   │   ├── resnet.py
│   │   └── efficientnet.py
│   ├── dataset.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
│
├── config/
│   └── config.yaml
│
├── outputs/
│   ├── models/
│   └── plots/
│
├── notebooks/
│
├── run.py
└── requirements.txt
```

---

## Technologies Used

- Python
- PyTorch
- Torchvision
- timm
- Flask
- Flask-CORS
- OpenCV
- NumPy
- Matplotlib
- HTML, CSS and JavaScript

---

## Dataset

The models were trained using the **CIFAKE** dataset, which contains approximately 100,000 images equally divided between real and AI-generated classes.

Training configuration:

- Train/Validation Split: 80/20
- Optimizer: Adam
- Learning Rate: 0.001
- Weight Decay: 0.0001
- Scheduler: ReduceLROnPlateau
- Early Stopping: Patience = 4
- Data Augmentation:
  - Random Horizontal Flip
  - Random Rotation
  - Color Jitter

Training was performed on a Google Colab T4 GPU.

---

## Grad-CAM Explainability

Grad-CAM was implemented to visualize which image regions contribute most to the model's predictions. The generated heatmaps help verify that the model focuses on meaningful visual patterns rather than irrelevant background information.

Example visualization:

```
outputs/gradcam/gradcam_samples.png
```

---

## Error Analysis

Evaluation on the test set produced the following results:

| Metric | Value |
|--------|-------|
| Test Images | 20,000 |
| Correct Predictions | 19,237 |
| Incorrect Predictions | 763 |
| Overall Accuracy | 96.19% |
| False Positives | 712 |
| False Negatives | 51 |

The model detects AI-generated images with very high recall while occasionally classifying real images as AI-generated.

---

## Running the Project

### Clone the repository

```bash
git clone https://github.com/sidda19/ai-image-detector.git
cd ai-image-detector
```

### Create a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install flask flask-cors timm opencv-python Pillow numpy matplotlib
```

### Download the trained model

Place the trained checkpoint (`efficientnet_best.pth`) inside:

```
outputs/models/
```

### Start the application

```bash
python run.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

## API

### GET /

Loads the web interface.

### GET /health

Returns API health status.

### GET /models

Displays information about the available models.

### POST /predict

Accepts an uploaded image and returns the prediction.

Example response:

```json
{
  "prediction": "FAKE",
  "confidence": 96.19,
  "model_name": "EfficientNet-B0",
  "inference_time": 0.23,
  "probabilities": {
    "FAKE": 96.19,
    "REAL": 3.81
  }
}
```

---

## Future Improvements

Possible extensions for this project include:

- Training on larger datasets such as GenImage
- Ensemble learning using multiple architectures
- Docker-based deployment
- Cloud hosting
- Support for high-resolution image inference

---

## Key Takeaways

- Transfer learning consistently outperformed a CNN trained from scratch.
- EfficientNet-B0 achieved the highest accuracy while using fewer parameters than ResNet18.
- Grad-CAM improved the interpretability of model predictions.
- Proper data augmentation and learning rate scheduling helped improve generalization.

---

## Future Improvements

Possible extensions for this project include:

- Training on larger datasets such as GenImage
- Ensemble learning using multiple architectures
- Docker-based deployment
- Cloud hosting
- Support for high-resolution image inference

# api/routes.py

import io
import os
import time
import base64

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import timm
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for servers
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from flask import render_template
from flask import Blueprint, request, jsonify
from PIL import Image
from torchvision import transforms

# ── Blueprint ──
# Blueprint groups related routes together
# Makes code modular — easy to add more route groups
api_bp = Blueprint("api", __name__)

# ── Global variables ──
# Load model once at startup, not on every request
# Loading model on every request = very slow API
MODEL      = None
DEVICE     = None
CLASS_NAMES = ["FAKE", "REAL"]
MODEL_NAME  = "EfficientNet-B0"

# ══════════════════════════════════
# MODEL LOADING
# ══════════════════════════════════

def load_model(model_path: str, device: torch.device) -> torch.nn.Module:
    """
    Load EfficientNet-B0 from checkpoint.
    Called once when server starts.
    """
    import timm
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2)
    model.load_state_dict(
        torch.load(model_path, map_location=device)
    )
    model = model.to(device)
    model.eval()
    print(f"[INFO] Model loaded from {model_path}")
    return model


def get_model():
    """
    Lazy loading — load model only when first request comes in.
    Returns cached model for subsequent requests.
    """
    global MODEL, DEVICE

    if MODEL is None:
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "outputs", "models", "efficientnet_best.pth"
        )
        MODEL = load_model(model_path, DEVICE)
        print(f"[INFO] Using device: {DEVICE}")

    return MODEL, DEVICE


# ══════════════════════════════════
# IMAGE PREPROCESSING
# ══════════════════════════════════

def preprocess_image(image: Image.Image) -> torch.Tensor:
    """
    Preprocess PIL image for model input.
    Must match the transforms used during training!
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std= [0.229, 0.224, 0.225]
        )
    ])
    return transform(image).unsqueeze(0)  # Add batch dimension


# ══════════════════════════════════
# GRAD-CAM
# ══════════════════════════════════

class GradCAM:
    def __init__(self, model, target_layer):
        self.model       = model
        self.gradients   = None
        self.activations = None
        self.fh = target_layer.register_forward_hook(self._save_act)
        self.bh = target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, m, i, o):
        self.activations = o.detach()

    def _save_grad(self, m, gi, go):
        self.gradients = go[0].detach()

    def generate(self, tensor, class_idx):
        out = self.model(tensor)
        self.model.zero_grad()
        one_hot = torch.zeros_like(out)
        one_hot[0][class_idx] = 1
        out.backward(gradient=one_hot)

        grads = self.gradients[0]
        acts  = self.activations[0]
        weights = grads.mean(dim=(1, 2))

        heatmap = torch.zeros(acts.shape[1:]).to(acts.device)
        for i, w in enumerate(weights):
            heatmap += w * acts[i]

        heatmap = F.relu(heatmap)
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap.cpu().numpy()

    def remove(self):
        self.fh.remove()
        self.bh.remove()


def generate_gradcam_b64(model, device, img_tensor, class_idx):
    """
    Generate Grad-CAM heatmap and return as base64 string.
    Base64 encoding allows sending image data in JSON response.
    """
    gradcam = GradCAM(model, model.conv_head)
    heatmap = gradcam.generate(img_tensor.to(device), class_idx)
    gradcam.remove()

    # Resize heatmap to 224x224
    heatmap_resized = cv2.resize(heatmap, (224, 224))

    # Apply colormap
    heatmap_colored = cm.jet(heatmap_resized)[:, :, :3]

    # Denormalize original image
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    orig = img_tensor.squeeze(0).cpu().numpy().transpose(1, 2, 0)
    orig = np.clip(orig * std + mean, 0, 1)

    # Overlay
    overlay = np.clip(0.6 * orig + 0.4 * heatmap_colored, 0, 1)
    overlay_uint8 = (overlay * 255).astype(np.uint8)

    # Convert to base64
    pil_img    = Image.fromarray(overlay_uint8)
    buffer     = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    b64_string = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return b64_string


# ══════════════════════════════════
# API ROUTES
# ══════════════════════════════════

@api_bp.route("/health", methods=["GET"])
def health():
    """
    Health check endpoint.
    Used to verify the API is running.
    Standard practice in production APIs.
    """
    return jsonify({
        "status":  "healthy",
        "model":   MODEL_NAME,
        "version": "1.0.0"
    })


@api_bp.route("/predict", methods=["POST"])
def predict():
    """
    Main prediction endpoint.

    Accepts: multipart/form-data with 'image' field
    Returns: JSON with prediction, confidence, gradcam, inference_time

    Flow:
    1. Validate request has image
    2. Load and preprocess image
    3. Run model inference
    4. Generate Grad-CAM heatmap
    5. Return JSON response
    """

    # ── Validate request ──
    if "image" not in request.files:
        return jsonify({
            "error": "No image provided. Send image as form-data with key 'image'"
        }), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        # ── Load image ──
        img = Image.open(file.stream).convert("RGB")
        img_tensor = preprocess_image(img)

        # ── Get model ──
        model, device = get_model()

        # ── Inference ──
        start_time = time.time()

        with torch.no_grad():
            output = model(img_tensor.to(device))
            probs  = torch.softmax(output, dim=1)[0]

        inference_time = round(time.time() - start_time, 3)

        # ── Results ──
        pred_class  = probs.argmax().item()
        confidence  = round(probs[pred_class].item() * 100, 2)
        prediction  = CLASS_NAMES[pred_class]

        # ── Grad-CAM ──
        gradcam_b64 = generate_gradcam_b64(
            model, device, img_tensor, pred_class
        )

        # ── Response ──
        return jsonify({
            "prediction":     prediction,
            "confidence":     confidence,
            "model_name":     MODEL_NAME,
            "inference_time": inference_time,
            "probabilities": {
                "FAKE": round(probs[0].item() * 100, 2),
                "REAL": round(probs[1].item() * 100, 2)
            },
            "gradcam_heatmap": gradcam_b64
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@api_bp.route("/models", methods=["GET"])
def models():
    """
    Returns available models info.
    Useful for frontend to know what models are available.
    """
    return jsonify({
        "models": [
            {
                "name":     "EfficientNet-B0",
                "accuracy": "96.19%",
                "roc_auc":  "0.9976",
                "params":   "5.3M"
            },
            {
                "name":     "ResNet18",
                "accuracy": "96.06%",
                "roc_auc":  "0.9941",
                "params":   "11.3M"
            },
            {
                "name":     "Baseline CNN",
                "accuracy": "94.92%",
                "roc_auc":  "0.9902",
                "params":   "7.4M"
            }
        ]
    })

@api_bp.route("/", methods=["GET"])
def index():
    """Serve the frontend."""
    return render_template("index.html")
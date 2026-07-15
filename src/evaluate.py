# src/evaluate.py

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm


def get_predictions(model, loader, device):
    """
    Run model on entire dataset and collect predictions.

    Returns:
        all_preds  : Predicted class indices
        all_labels : True class indices
        all_probs  : Softmax probabilities for class 1 (REAL)
    """
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Getting predictions"):
            images  = images.to(device)
            outputs = model(images)                          # Raw logits
            probs   = torch.softmax(outputs, dim=1)         # Convert to probabilities
            preds   = outputs.argmax(dim=1)                 # Predicted class

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())     # Prob of class 1

    return (
        np.array(all_preds),
        np.array(all_labels),
        np.array(all_probs)
    )


def evaluate_model(model, loader, device, class_names, model_name, plots_dir):
    """
    Full evaluation pipeline:
    - Accuracy, Precision, Recall, F1
    - ROC-AUC score
    - Confusion Matrix plot
    - ROC Curve plot

    Args:
        model      : Trained PyTorch model
        loader     : Test DataLoader
        device     : torch.device
        class_names: ['FAKE', 'REAL']
        model_name : Used for plot titles and filenames
        plots_dir  : Where to save plots
    """

    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    preds, labels, probs = get_predictions(model, loader, device)

    # ── Metrics ──
    acc    = accuracy_score(labels, preds)
    auc    = roc_auc_score(labels, probs)
    report = classification_report(labels, preds, target_names=class_names)

    print(f"\n{'='*50}")
    print(f"  Evaluation Results: {model_name}")
    print(f"{'='*50}")
    print(f"  Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(f"\nClassification Report:\n{report}")

    # ── Plot 1: Confusion Matrix ──
    cm  = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13)
    plt.tight_layout()
    save_path = plots_dir / f"{model_name}_confusion_matrix.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"[INFO] Saved: {save_path}")

    # ── Plot 2: ROC Curve ──
    fpr, tpr, _ = roc_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#3498db", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)     # Random classifier baseline
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {model_name}", fontsize=13)
    ax.legend(loc="lower right")
    plt.tight_layout()
    save_path = plots_dir / f"{model_name}_roc_curve.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"[INFO] Saved: {save_path}")

    return {"accuracy": acc, "roc_auc": auc, "report": report}


def plot_training_history(history: dict, model_name: str, plots_dir: str):
    """
    Plot training and validation loss/accuracy curves.
    These curves tell you if the model is overfitting or underfitting.
    """
    plots_dir = Path(plots_dir)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss curve
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#e74c3c")
    axes[0].plot(epochs, history["val_loss"],   label="Val Loss",   color="#3498db")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # Accuracy curve
    axes[1].plot(epochs, history["train_acc"], label="Train Acc", color="#e74c3c")
    axes[1].plot(epochs, history["val_acc"],   label="Val Acc",   color="#3498db")
    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.suptitle(f"Training History — {model_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path = plots_dir / f"{model_name}_training_history.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"[INFO] Saved: {save_path}")
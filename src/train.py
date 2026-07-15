import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path
from tqdm import tqdm
import time

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="Training", leave=False):
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)
    return total_loss / total, correct / total

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating", leave=False):
            images  = images.to(device)
            labels  = labels.to(device)
            outputs = model(images)
            loss    = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds       = outputs.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += labels.size(0)
    return total_loss / total, correct / total

def train_model(model, train_loader, val_loader, config, device, model_name="model"):
    train_cfg = config["training"]
    save_dir  = Path(config["paths"]["model_save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"]
    )
    # verbose removed — fixed!
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_val_loss           = float("inf")
    patience_counter        = 0
    early_stopping_patience = train_cfg["early_stopping_patience"]

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss":   [], "val_acc":   []
    }

    # count_parameters works for both CNN and ResNet
    try:
        param_count = model.count_parameters()
    except AttributeError:
        param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n{'='*55}")
    print(f"  Training : {model_name}")
    print(f"  Params   : {param_count:,}")
    print(f"  Device   : {device}")
    print(f"{'='*55}\n")

    for epoch in range(1, train_cfg["epochs"] + 1):
        start = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device
        )
        scheduler.step(val_loss)

        elapsed = time.time() - start
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch:02d}/{train_cfg['epochs']}] "
            f"| Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} "
            f"| Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} "
            f"| Time: {elapsed:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            checkpoint_path  = save_dir / f"{model_name}_best.pth"
            torch.save({
                "epoch":           epoch,
                "model_state":     model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_loss":        val_loss,
                "val_acc":         val_acc,
            }, checkpoint_path)
            print(f"  ✓ Saved best model → {checkpoint_path}")
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"\n[Early Stopping] No improvement for {early_stopping_patience} epochs.")
                break

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    return history

print("train_model function ready!")
# =============================================================================
# training.py
# Handles: Model building, training loop, evaluation, saving
# =============================================================================

import os
import copy
import time
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import models
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from tqdm import tqdm

try:
    import timm  # for EfficientNet
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 ▸ MODEL BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_model(arch: str = "resnet50",
                num_classes: int = 2,
                dropout_rate: float = 0.4,
                pretrained: bool = True) -> nn.Module:
    """
    Build a pretrained model with a custom classification head.

    ┌─────────────────────────────────────────────────────┐
    │           TRANSFER LEARNING — SIMPLE EXPLANATION    │
    │                                                     │
    │  Imagine a doctor who spent 10 years studying       │
    │  general medicine (ImageNet training on 1M images). │
    │  Now they specialise in skin cancer (fine-tuning).  │
    │  They don't start from zero — they already know     │
    │  how to read images, detect edges, colours, etc.    │
    │                                                     │
    │  We freeze the early layers (basic skills)          │
    │  and only re-train the final layers (specialisation)│
    └─────────────────────────────────────────────────────┘

    Supported architectures:
        • resnet18  — fastest, good for quick experiments
        • resnet50  — balanced accuracy / speed  ← default
        • efficientnet_b3 — best accuracy, slightly slower

    Args:
        arch        : one of 'resnet18', 'resnet50', 'efficientnet_b3'
        num_classes : 2 for binary, 7 for multi-class
        dropout_rate: probability of dropping a neuron during training
                      (prevents the model from memorising training data)
        pretrained  : use ImageNet weights (always recommended)
    """
    print(f"🏗️  Building model: {arch}  |  classes={num_classes}  "
          f"|  dropout={dropout_rate}")

    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model   = models.resnet18(weights=weights)
        in_feat = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(in_feat, num_classes)
        )

    elif arch == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model   = models.resnet50(weights=weights)
        in_feat = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(in_feat, num_classes)
        )

    elif arch == "efficientnet_b3":
        if not TIMM_AVAILABLE:
            raise ImportError("Run:  pip install timm")
        model = timm.create_model("efficientnet_b3",
                                  pretrained=pretrained,
                                  num_classes=0)  # remove head
        in_feat = model.num_features
        model.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(in_feat, num_classes)
        )

    else:
        raise ValueError(f"Unknown arch '{arch}'. "
                         "Choose: resnet18, resnet50, efficientnet_b3")

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters()
                           if p.requires_grad)
    print(f"   Total params    : {total_params:,}")
    print(f"   Trainable params: {trainable_params:,}")
    return model


def freeze_backbone(model: nn.Module, arch: str = "resnet50") -> None:
    """
    Freeze all layers except the final classification head.
    Use this for the first few epochs to stabilise training.

    Simple explanation:
        Like a new specialist — first they just apply their general
        knowledge (frozen backbone). Later we unfreeze and let them
        fine-tune everything.
    """
    for name, param in model.named_parameters():
        if "fc" not in name and "classifier" not in name:
            param.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"🔒 Backbone frozen. Trainable params: {trainable:,}")


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze all layers for full fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"🔓 All layers unfrozen. Trainable params: {total:,}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 ▸ EARLY STOPPING
# ─────────────────────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Stop training when validation loss stops improving.

    Simple explanation:
        If the model isn't getting better after 'patience' epochs,
        it's probably overfitting (memorising training data instead of
        learning real patterns). We stop and restore the best weights.
    """

    def __init__(self, patience: int = 7, min_delta: float = 1e-4,
                 restore_best: bool = True):
        self.patience     = patience
        self.min_delta    = min_delta
        self.restore_best = restore_best
        self.counter      = 0
        self.best_loss    = float("inf")
        self.best_weights = None
        self.stop         = False

    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss    = val_loss
            self.counter      = 0
            if self.restore_best:
                self.best_weights = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            print(f"   ⏳ EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.stop = True
                if self.restore_best and self.best_weights:
                    model.load_state_dict(self.best_weights)
                    print("   🔄 Restored best model weights.")
        return self.stop


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 ▸ TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def train_model(model: nn.Module,
                train_loader,
                val_loader,
                num_epochs: int = 30,
                lr: float = 1e-4,
                class_weights=None,
                device: str = None,
                save_dir: str = "checkpoints",
                arch: str = "resnet50") -> dict:
    """
    Full training loop with validation, early stopping, and LR scheduling.

    Returns:
        history dict with train/val loss and accuracy per epoch.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n🚀 Training on: {device.upper()}")
    os.makedirs(save_dir, exist_ok=True)

    model = model.to(device)

    # Loss function
    if class_weights is not None:
        class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer  (Adam = Adaptive Moment Estimation — adjusts lr per parameter)
    optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()),
                     lr=lr, weight_decay=1e-4)

    # Scheduler: gradually reduce lr — helps fine-tune in later epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    early_stop = EarlyStopping(patience=7)

    history = {"train_loss": [], "val_loss": [],
               "train_acc":  [], "val_acc":  []}
    best_val_acc = 0.0

    # ── Phase 1: train only the head (first 5 epochs) ──────────────────────
    print("\n📌 Phase 1: Training classification head only (5 epochs)…")
    freeze_backbone(model, arch)
    _run_epochs(model, train_loader, val_loader, criterion,
                optimizer, scheduler, device, num_epochs=5,
                history=history, early_stop=None,
                save_dir=save_dir, best_val_acc=best_val_acc,
                phase="warmup")

    # ── Phase 2: fine-tune all layers ──────────────────────────────────────
    print("\n📌 Phase 2: Fine-tuning all layers…")
    unfreeze_all(model)
    optimizer = Adam(model.parameters(), lr=lr * 0.1, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-7)

    best_val_acc = _run_epochs(model, train_loader, val_loader, criterion,
                               optimizer, scheduler, device,
                               num_epochs=num_epochs,
                               history=history, early_stop=early_stop,
                               save_dir=save_dir, best_val_acc=best_val_acc,
                               phase="finetune")

    print(f"\n🏆 Training complete. Best Val Accuracy: {best_val_acc:.2f}%")
    plot_training_history(history, save_dir)
    return history


def _run_epochs(model, train_loader, val_loader, criterion,
                optimizer, scheduler, device, num_epochs,
                history, early_stop, save_dir, best_val_acc, phase):
    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        # ── Train ────────────────────────────────────────────────────────
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for imgs, labels in tqdm(train_loader, desc=f"  Epoch {epoch} [Train]",
                                 leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss    = criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss    += loss.item() * imgs.size(0)
            preds          = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total   += imgs.size(0)

        train_loss /= train_total
        train_acc   = 100.0 * train_correct / train_total

        # ── Validate ──────────────────────────────────────────────────────
        val_loss, val_acc = _validate(model, val_loader, criterion, device)

        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"  Epoch {epoch:3d}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.2f}% | "
              f"⏱ {elapsed:.1f}s")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            path = os.path.join(save_dir, f"best_model_{phase}.pth")
            torch.save(model.state_dict(), path)
            print(f"  💾 Best model saved → {path}  ({val_acc:.2f}%)")

        if early_stop and early_stop(val_loss, model):
            print("  🛑 Early stopping triggered.")
            break

    return best_val_acc


@torch.no_grad()
def _validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs     = model(imgs)
        loss        = criterion(outputs, labels)
        total_loss += loss.item() * imgs.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)
    return total_loss / total, 100.0 * correct / total


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 ▸ EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_model(model: nn.Module, val_loader,
                   class_names: list, device: str = None,
                   save_dir: str = "checkpoints") -> dict:
    """
    Full evaluation: accuracy, precision, recall, F1, confusion matrix.

    Simple explanation of metrics:
        • Accuracy  : of all predictions, how many were correct?
        • Precision : when we say 'malignant', how often are we right?
        • Recall    : of all actual malignant cases, how many did we catch?
                      (Very important — missing a cancer is dangerous!)
        • F1-score  : harmonic mean of precision & recall (balance)
        • Confusion Matrix: table showing correct vs incorrect predictions
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.eval()
    model.to(device)
    all_preds, all_labels = [], []

    for imgs, labels in tqdm(val_loader, desc="Evaluating"):
        imgs   = imgs.to(device)
        outputs = model(imgs)
        preds   = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    avg = "binary" if len(class_names) == 2 else "macro"
    results = {
        "accuracy":  accuracy_score(all_labels, all_preds) * 100,
        "precision": precision_score(all_labels, all_preds,
                                     average=avg, zero_division=0) * 100,
        "recall":    recall_score(all_labels, all_preds,
                                  average=avg, zero_division=0) * 100,
        "f1":        f1_score(all_labels, all_preds,
                              average=avg, zero_division=0) * 100,
    }

    print("\n" + "="*55)
    print("📊  EVALUATION RESULTS")
    print("="*55)
    print(f"  Accuracy  : {results['accuracy']:.2f}%")
    print(f"  Precision : {results['precision']:.2f}%")
    print(f"  Recall    : {results['recall']:.2f}%")
    print(f"  F1-Score  : {results['f1']:.2f}%")
    print("="*55)
    print("\n📋 Detailed Classification Report:")
    print(classification_report(all_labels, all_preds,
                                target_names=class_names, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    _plot_confusion_matrix(cm, class_names, save_dir)

    results["confusion_matrix"] = cm.tolist()
    results["class_names"]      = class_names

    # Save results
    with open(os.path.join(save_dir, "eval_results.json"), "w") as f:
        json.dump({k: v for k, v in results.items()
                   if k != "confusion_matrix"}, f, indent=2)

    return results


def _plot_confusion_matrix(cm, class_names, save_dir):
    plt.figure(figsize=(max(6, len(class_names) * 1.5),
                         max(5, len(class_names) * 1.2)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=120)
    plt.show()
    print(f"💾 Confusion matrix saved → {path}")


def plot_training_history(history: dict, save_dir: str = "checkpoints"):
    """Plot training & validation loss and accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss",
             markersize=4)
    ax1.plot(epochs, history["val_loss"],   "r-o", label="Val Loss",
             markersize=4)
    ax1.set_title("Loss Curve", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], "b-o", label="Train Accuracy",
             markersize=4)
    ax2.plot(epochs, history["val_acc"],   "r-o", label="Val Accuracy",
             markersize=4)
    ax2.set_title("Accuracy Curve", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "training_history.png")
    plt.savefig(path, dpi=120)
    plt.show()
    print(f"💾 Training history saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 ▸ SAVE / LOAD HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def save_checkpoint(model: nn.Module, path: str, meta: dict = None):
    """Save model weights + optional metadata."""
    payload = {"state_dict": model.state_dict()}
    if meta:
        payload.update(meta)
    torch.save(payload, path)
    print(f"💾 Checkpoint saved → {path}")


def load_checkpoint(model: nn.Module, path: str,
                    device: str = "cpu") -> nn.Module:
    """Load weights into an already-built model."""
    payload = torch.load(path, map_location=device)
    if "state_dict" in payload:
        model.load_state_dict(payload["state_dict"])
    else:
        model.load_state_dict(payload)
    model.eval()
    print(f"✅ Loaded checkpoint from → {path}")
    return model

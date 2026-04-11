# =============================================================================
# prediction.py
# Handles: Single-image inference, risk assessment, Grad-CAM explainability
# =============================================================================

import os
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")          # headless-safe backend
import matplotlib.pyplot as plt
import matplotlib.cm as cm


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 ▸ INFERENCE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

CLASS_NAMES_BINARY = ["Benign", "Malignant"]
CLASS_NAMES_7 = ["Melanoma", "Melanocytic Nevi", "Basal Cell Carcinoma",
                  "Actinic Keratoses", "Benign Keratosis",
                  "Dermatofibroma", "Vascular Lesions"]

# Risk thresholds (for the malignant / highest-risk class probability)
RISK_LEVELS = [
    (0.40, "🟢 LOW RISK",    "Low probability of malignancy. "
                              "Regular self-monitoring advised."),
    (0.70, "🟡 MEDIUM RISK", "Moderate probability of malignancy. "
                              "Schedule a dermatologist appointment soon."),
    (1.01, "🔴 HIGH RISK",   "High probability of malignancy. "
                              "URGENT: See a dermatologist or oncologist immediately."),
]


def preprocess_image(image_input, img_size: int = 224) -> torch.Tensor:
    """
    Load and preprocess a single image for inference.

    Args:
        image_input: str (file path) or PIL.Image or np.ndarray
        img_size   : target size (default 224)

    Returns:
        Tensor of shape [1, 3, H, W]
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, np.ndarray):
        img = Image.fromarray(cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
                               if image_input.shape[2] == 3 else image_input)
    else:
        img = image_input.convert("RGB")  # assume PIL

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return tf(img).unsqueeze(0)  # [1, C, H, W]


@torch.no_grad()
def predict(model: nn.Module,
            image_input,
            class_names: list = None,
            device: str = None,
            img_size: int = 224) -> dict:
    """
    Predict class and confidence for a single image.

    Returns dict:
        {
          "class_idx"      : int,
          "class_name"     : str,
          "confidence"     : float  (0–1),
          "confidence_pct" : float  (0–100),
          "probabilities"  : list[float],
          "risk_level"     : str,
          "risk_description": str,
          "recommendation" : str,
        }
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if class_names is None:
        class_names = CLASS_NAMES_BINARY

    model.eval()
    model.to(device)

    tensor = preprocess_image(image_input, img_size).to(device)
    logits = model(tensor)
    probs  = F.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx  = int(np.argmax(probs))
    pred_name = class_names[pred_idx]
    confidence = float(probs[pred_idx])

    # For risk: use the probability of the "malignant" class (or highest-risk)
    # Binary → index 1 (Malignant); 7-class → index 0 (Melanoma) or max
    if len(class_names) == 2:
        risk_prob = float(probs[1])       # prob of Malignant
    else:
        malignant_idxs = [0, 2, 3]       # mel, bcc, akiec
        risk_prob = float(max(probs[i] for i in malignant_idxs))

    risk_level, risk_desc = _get_risk(risk_prob)
    recommendation        = _get_recommendation(risk_level, risk_prob)

    return {
        "class_idx"       : pred_idx,
        "class_name"      : pred_name,
        "confidence"      : confidence,
        "confidence_pct"  : confidence * 100,
        "probabilities"   : probs.tolist(),
        "class_names"     : class_names,
        "risk_level"      : risk_level,
        "risk_description": risk_desc,
        "recommendation"  : recommendation,
        "risk_prob"       : risk_prob,
    }


def _get_risk(risk_prob: float) -> tuple:
    for threshold, level, desc in RISK_LEVELS:
        if risk_prob < threshold:
            return level, desc
    return RISK_LEVELS[-1][1], RISK_LEVELS[-1][2]


def _get_recommendation(risk_level: str, risk_prob: float) -> str:
    """
    Generate a doctor recommendation message based on risk level.

    Simple explanation:
        This mimics a triage system used in clinics — directing patients
        to the right level of care based on their test results.
    """
    if "LOW" in risk_level:
        return (
            "✅ No immediate action required.\n"
            "• Perform monthly self-examinations.\n"
            "• Apply sunscreen daily (SPF 30+).\n"
            "• Schedule routine annual skin check."
        )
    elif "MEDIUM" in risk_level:
        return (
            "⚠️ Medical consultation recommended within 2–4 weeks.\n"
            "• Book an appointment with a dermatologist.\n"
            "• Avoid prolonged sun exposure.\n"
            "• Document any changes in size, shape, or colour.\n"
            "• Do not attempt self-treatment."
        )
    else:
        return (
            "🚨 URGENT: Seek medical attention as soon as possible.\n"
            "• Contact a dermatologist or oncologist TODAY.\n"
            "• Bring this report and the original image.\n"
            "• A biopsy may be required for definitive diagnosis.\n"
            "⚠️  This AI is a screening tool, NOT a diagnosis."
        )


def print_prediction(result: dict, patient: dict = None) -> None:
    """Pretty-print prediction results to console."""
    print("\n" + "="*55)
    print("🔬  SKIN CANCER DETECTION RESULT")
    print("="*55)
    if patient:
        print(f"  Patient   : {patient.get('name', 'N/A')}")
        print(f"  Age / Sex : {patient.get('age', 'N/A')} / "
              f"{patient.get('gender', 'N/A')}")
        print("-"*55)
    print(f"  Prediction : {result['class_name']}")
    print(f"  Confidence : {result['confidence_pct']:.1f}%")
    print(f"  Risk Level : {result['risk_level']}")
    print(f"  Risk Prob  : {result['risk_prob']*100:.1f}%")
    print("-"*55)
    print("  All class probabilities:")
    for name, prob in zip(result["class_names"], result["probabilities"]):
        bar = "█" * int(prob * 30)
        print(f"    {name:25s} {prob*100:5.1f}%  {bar}")
    print("-"*55)
    print(f"  Risk Description:\n  {result['risk_description']}")
    print("-"*55)
    print(f"  Recommendation:\n{result['recommendation']}")
    print("="*55)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 ▸ GRAD-CAM EXPLAINABILITY
# ─────────────────────────────────────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.

    ┌─────────────────────────────────────────────────────┐
    │           GRAD-CAM — SIMPLE EXPLANATION             │
    │                                                     │
    │  Imagine showing a doctor an X-ray and asking       │
    │  "which part made you say cancer?"                  │
    │  Grad-CAM does exactly that for AI.                 │
    │                                                     │
    │  It tracks which pixels in the last convolutional   │
    │  layer had the biggest influence on the prediction, │
    │  then draws a heatmap over the image.               │
    │                                                     │
    │  Red  = regions the model focused on most           │
    │  Blue = regions the model mostly ignored            │
    │                                                     │
    │  This helps doctors:                                │
    │  • Verify the model is looking at the lesion        │
    │    (not background artifacts)                       │
    │  • Build trust in AI-assisted diagnosis             │
    │  • Spot model errors early                          │
    └─────────────────────────────────────────────────────┘
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module = None,
                 arch: str = "resnet50"):
        self.model        = model
        self.arch         = arch
        self.gradients    = None
        self.activations  = None
        self._handles     = []

        if target_layer is None:
            target_layer = self._auto_target_layer()

        self._register_hooks(target_layer)

    def _auto_target_layer(self) -> nn.Module:
        """Automatically pick the last conv layer."""
        if self.arch in ("resnet18", "resnet50"):
            return self.model.layer4[-1]
        elif "efficientnet" in self.arch:
            return self.model.conv_head
        else:
            # Fallback: last Conv2d layer
            last_conv = None
            for module in self.model.modules():
                if isinstance(module, nn.Conv2d):
                    last_conv = module
            return last_conv

    def _register_hooks(self, layer: nn.Module):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self._handles.append(layer.register_forward_hook(forward_hook))
        self._handles.append(layer.register_full_backward_hook(backward_hook))

    def generate(self, image_input, target_class: int = None,
                 img_size: int = 224, device: str = "cpu") -> np.ndarray:
        """
        Generate a Grad-CAM heatmap.

        Returns:
            heatmap as np.ndarray of shape [H, W], values 0–1
        """
        self.model.eval()
        self.model.to(device)

        tensor = preprocess_image(image_input, img_size).to(device)
        tensor.requires_grad_(True)

        logits = self.model(tensor)
        if target_class is None:
            target_class = logits.argmax(dim=1).item()

        self.model.zero_grad()
        score = logits[0, target_class]
        score.backward()

        # Global average pool the gradients
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # [1, C, 1, 1]
        cam     = (weights * self.activations).sum(dim=1, keepdim=True)
        cam     = F.relu(cam)

        # Resize to image dimensions
        cam = F.interpolate(cam, size=(img_size, img_size),
                            mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Normalize to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        return cam

    def remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()


def generate_gradcam_overlay(model: nn.Module,
                              image_input,
                              target_class: int = None,
                              arch: str = "resnet50",
                              img_size: int = 224,
                              device: str = "cpu",
                              alpha: float = 0.45) -> np.ndarray:
    """
    Generate and overlay Grad-CAM heatmap on the original image.

    Returns:
        overlay image as np.ndarray [H, W, 3] in RGB format
    """
    # Load original image (resized)
    if isinstance(image_input, str):
        orig = cv2.imread(image_input)
        orig = cv2.resize(orig, (img_size, img_size))
        orig = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
    elif isinstance(image_input, np.ndarray):
        orig = cv2.resize(image_input, (img_size, img_size))
        if orig.shape[2] == 3 and orig.dtype == np.uint8:
            pass  # assume RGB
    else:
        orig = np.array(image_input.resize((img_size, img_size)))

    grad_cam   = GradCAM(model, arch=arch)
    heatmap    = grad_cam.generate(image_input, target_class, img_size, device)
    grad_cam.remove_hooks()

    # Apply colour map
    heatmap_colored = cm.jet(heatmap)[:, :, :3]           # [H, W, 3] float
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)

    # Blend
    orig_float     = orig.astype(np.float32)
    heatmap_float  = heatmap_colored.astype(np.float32)
    overlay        = (orig_float * (1 - alpha) + heatmap_float * alpha)
    overlay        = np.clip(overlay, 0, 255).astype(np.uint8)
    return overlay


def plot_gradcam(model: nn.Module,
                 image_input,
                 result: dict,
                 arch: str = "resnet50",
                 device: str = "cpu",
                 save_path: str = None) -> plt.Figure:
    """
    Plot: original | heatmap | overlay  side by side.
    Returns the matplotlib Figure (so Streamlit can display it).
    """
    overlay = generate_gradcam_overlay(
        model, image_input,
        target_class=result["class_idx"],
        arch=arch, device=device
    )

    if isinstance(image_input, str):
        orig = np.array(Image.open(image_input).convert("RGB").resize((224, 224)))
    elif isinstance(image_input, np.ndarray):
        orig = cv2.resize(image_input, (224, 224))
    else:
        orig = np.array(image_input.resize((224, 224)))

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].imshow(orig)
    axes[0].set_title("Original Image", fontweight="bold")
    axes[0].axis("off")

    # Heatmap-only
    heatmap_solo = generate_gradcam_overlay(
        model, image_input,
        target_class=result["class_idx"],
        arch=arch, device=device, alpha=0.9
    )
    axes[1].imshow(heatmap_solo)
    axes[1].set_title("Grad-CAM Heatmap\n(Red = Important Region)",
                       fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title(
        f"Overlay\n{result['class_name']} | "
        f"{result['confidence_pct']:.1f}% | {result['risk_level']}",
        fontweight="bold"
    )
    axes[2].axis("off")

    plt.suptitle("🔍 Grad-CAM Explainability — Model Attention Map",
                  fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=130, bbox_inches="tight")
        print(f"💾 Grad-CAM saved → {save_path}")

    return fig

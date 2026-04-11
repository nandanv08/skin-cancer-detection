# =============================================================================
# preprocessing.py
# Handles: Dataset loading, image organization, quality checks, augmentation
# =============================================================================

import os
import shutil
import zipfile
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 ▸ UNZIP & ORGANIZE DATASET
# ─────────────────────────────────────────────────────────────────────────────

# HAM10000 skin-lesion labels
# Benign  → df (dermatofibroma), nv (melanocytic nevi), vasc (vascular lesions), bkl (benign keratosis)
# Malignant → mel (melanoma), bcc (basal cell carcinoma), akiec (actinic keratosis)

BENIGN_CLASSES    = {"df", "nv", "vasc", "bkl"}
MALIGNANT_CLASSES = {"mel", "bcc", "akiec"}

# Full label map for 7-class (multi-class) mode
LABEL_MAP_7 = {
    "mel":   0,   # Melanoma
    "nv":    1,   # Melanocytic Nevi
    "bcc":   2,   # Basal Cell Carcinoma
    "akiec": 3,   # Actinic Keratoses
    "bkl":   4,   # Benign Keratosis
    "df":    5,   # Dermatofibroma
    "vasc":  6,   # Vascular Lesions
}

CLASS_NAMES_7 = {v: k for k, v in LABEL_MAP_7.items()}
CLASS_NAMES_BINARY = {0: "Benign", 1: "Malignant"}


def unzip_dataset(zip_path: str, extract_to: str = "ham10000_raw") -> str:
    """
    Unzip the HAM10000 zip file.

    Simple explanation:
        Think of the zip file as a compressed suitcase — we unpack it
        so Python can see all the images inside.

    Args:
        zip_path  : Path to the .zip file you uploaded to Colab.
        extract_to: Folder name where images will be placed.

    Returns:
        Path to the extracted folder.
    """
    os.makedirs(extract_to, exist_ok=True)
    print(f"📦 Unzipping {zip_path} → {extract_to} …")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    print("✅ Unzip complete!")
    return extract_to


def organize_binary(raw_folder: str, csv_path: str,
                    out_folder: str = "dataset_binary") -> None:
    """
    Sort images into  dataset_binary/benign/  and  dataset_binary/malignant/
    using the metadata CSV.

    Simple explanation:
        The CSV is like a cheat-sheet that tells us which image belongs
        to which disease. We use it to move images into two labelled bins.
    """
    df = pd.read_csv(csv_path)
    for split in ["train", "val"]:
        for cls in ["benign", "malignant"]:
            os.makedirs(os.path.join(out_folder, split, cls), exist_ok=True)

    # 80 / 20 train-val split (deterministic)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    split_idx = int(len(df) * 0.8)
    df["split"] = "val"
    df.iloc[:split_idx, df.columns.get_loc("split")] = "train"

    # Locate all images (HAM10000 has images in multiple sub-folders)
    image_paths = {}
    for path in Path(raw_folder).rglob("*.jpg"):
        image_paths[path.stem] = str(path)

    moved, skipped = 0, 0
    for _, row in df.iterrows():
        img_id  = row["image_id"]
        dx      = row["dx"]
        split   = row["split"]
        label   = "malignant" if dx in MALIGNANT_CLASSES else "benign"
        src     = image_paths.get(img_id)
        if src is None:
            skipped += 1
            continue
        dst_dir = os.path.join(out_folder, split, label)
        shutil.copy2(src, os.path.join(dst_dir, os.path.basename(src)))
        moved += 1

    print(f"✅ Organized {moved} images  |  ⚠️  Skipped {skipped} (not found)")
    _print_class_counts(out_folder)


def organize_multiclass(raw_folder: str, csv_path: str,
                        out_folder: str = "dataset_7class") -> None:
    """
    Sort images into 7 disease folders for multi-class classification.
    Same idea as organize_binary but with 7 bins instead of 2.
    """
    df = pd.read_csv(csv_path)
    for split in ["train", "val"]:
        for cls in LABEL_MAP_7:
            os.makedirs(os.path.join(out_folder, split, cls), exist_ok=True)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    split_idx = int(len(df) * 0.8)
    df["split"] = "val"
    df.iloc[:split_idx, df.columns.get_loc("split")] = "train"

    image_paths = {}
    for path in Path(raw_folder).rglob("*.jpg"):
        image_paths[path.stem] = str(path)

    moved, skipped = 0, 0
    for _, row in df.iterrows():
        img_id = row["image_id"]
        dx     = row["dx"]
        split  = row["split"]
        src    = image_paths.get(img_id)
        if src is None or dx not in LABEL_MAP_7:
            skipped += 1
            continue
        dst_dir = os.path.join(out_folder, split, dx)
        shutil.copy2(src, os.path.join(dst_dir, os.path.basename(src)))
        moved += 1

    print(f"✅ Organized {moved} images into 7 classes  |  ⚠️  Skipped {skipped}")
    _print_class_counts(out_folder)


def _print_class_counts(folder: str) -> None:
    print("\n📊 Class distribution:")
    for split in sorted(os.listdir(folder)):
        split_path = os.path.join(folder, split)
        if not os.path.isdir(split_path):
            continue
        print(f"  [{split}]")
        for cls in sorted(os.listdir(split_path)):
            cls_path = os.path.join(split_path, cls)
            count = len(os.listdir(cls_path))
            print(f"    {cls:15s} → {count} images")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 ▸ IMAGE QUALITY CHECK
# ─────────────────────────────────────────────────────────────────────────────

def check_blur(image_path: str, threshold: float = 100.0) -> bool:
    """
    Returns True if image is sharp enough, False if blurry.

    Simple explanation:
        We use the "Laplacian" trick — it measures how quickly pixel
        brightness changes. A blurry image has gentle changes (low score);
        a sharp image has sudden edges (high score).
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return False
    variance = cv2.Laplacian(img, cv2.CV_64F).var()
    return variance >= threshold


def check_brightness(image_path: str,
                     low: float = 40.0,
                     high: float = 220.0) -> bool:
    """
    Returns True if average brightness is within acceptable range.

    Simple explanation:
        Too dark or too bright images give the model bad information —
        like trying to read a page that's too dim or washed out by sunlight.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return False
    mean_brightness = img.mean()
    return low <= mean_brightness <= high


def quality_filter_folder(folder: str, blur_threshold: float = 80.0,
                           brightness_low: float = 30.0,
                           brightness_high: float = 230.0) -> dict:
    """
    Scans a folder and reports image quality. Does NOT delete — just reports.

    Returns:
        dict with counts of good / blurry / dark / bright images.
    """
    stats = {"good": 0, "blurry": 0, "dark_or_bright": 0}
    for root, _, files in os.walk(folder):
        for f in files:
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            path = os.path.join(root, f)
            if not check_blur(path, blur_threshold):
                stats["blurry"] += 1
            elif not check_brightness(path, brightness_low, brightness_high):
                stats["dark_or_bright"] += 1
            else:
                stats["good"] += 1
    print(f"🔍 Quality report → {stats}")
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 ▸ TRANSFORMS & AUGMENTATION
# ─────────────────────────────────────────────────────────────────────────────

def get_transforms(mode: str = "train", img_size: int = 224):
    """
    Return image transforms for train or val/test.

    Simple explanation — WHY augmentation helps:
        The model only sees a limited number of photos.
        By flipping, rotating, and zooming, we artificially create
        thousands of 'new' versions of each image.
        This teaches the model to recognise skin lesions from any angle,
        lighting, or zoom level — just like a doctor who has seen many cases.

    Train transforms (augmentation ON):
        • RandomHorizontalFlip   → mirrors image left-right
        • RandomVerticalFlip     → mirrors image upside-down
        • RandomRotation(20°)    → small rotation
        • ColorJitter            → brightness / contrast variation
        • RandomResizedCrop      → random zoom & crop
        • Normalize              → centres pixel values around 0
                                   (ImageNet mean/std works for medical images too)

    Val/Test transforms (augmentation OFF):
        • Only resize + normalize — we want fair, consistent evaluation.
    """
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std  = [0.229, 0.224, 0.225]

    if mode == "train":
        return transforms.Compose([
            transforms.Resize((img_size + 20, img_size + 20)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                   saturation=0.1, hue=0.05),
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])
    else:  # val / test / inference
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])


# Albumentations version (optional — slightly more augmentation options)
def get_albumentations_transforms(mode: str = "train", img_size: int = 224):
    if mode == "train":
        return A.Compose([
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.Rotate(limit=20, p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, p=0.4),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.GridDistortion(p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 ▸ PYTORCH DATASET CLASS
# ─────────────────────────────────────────────────────────────────────────────

class SkinDataset(Dataset):
    """
    Custom PyTorch Dataset.

    Simple explanation:
        PyTorch needs a 'Dataset' object — a smart list that knows how to
        load each image and its label on demand (lazy loading), so we
        don't run out of RAM.
    """

    def __init__(self, root_dir: str, transform=None, mode: str = "binary"):
        """
        Args:
            root_dir  : e.g. 'dataset_binary/train'
            transform : torchvision transforms
            mode      : 'binary' or 'multiclass'
        """
        self.root_dir  = root_dir
        self.transform = transform
        self.mode      = mode
        self.samples   = []   # list of (image_path, label_idx)
        self.classes   = sorted(os.listdir(root_dir))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        for cls in self.classes:
            cls_dir = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append(
                        (os.path.join(cls_dir, fname),
                         self.class_to_idx[cls])
                    )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def get_dataloaders(dataset_root: str, batch_size: int = 32,
                    img_size: int = 224, num_workers: int = 2,
                    mode: str = "binary"):
    """
    Create train and val DataLoaders.

    Simple explanation:
        DataLoaders are conveyor belts — they automatically feed batches
        of images to the GPU during training so the GPU is never idle.
    """
    train_tf = get_transforms("train", img_size)
    val_tf   = get_transforms("val",   img_size)

    train_ds = SkinDataset(os.path.join(dataset_root, "train"), train_tf, mode)
    val_ds   = SkinDataset(os.path.join(dataset_root, "val"),   val_tf,   mode)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)

    print(f"✅ DataLoaders ready")
    print(f"   Train: {len(train_ds)} images | Val: {len(val_ds)} images")
    print(f"   Classes: {train_ds.class_to_idx}")
    return train_loader, val_loader, train_ds.class_to_idx


def compute_class_weights(dataset_root: str, num_classes: int,
                          mode: str = "binary") -> torch.Tensor:
    """
    Compute inverse-frequency class weights to handle class imbalance.

    Simple explanation:
        HAM10000 has ~7x more benign than malignant images.
        Without correction the model would just always predict 'benign'
        and still get 87% accuracy — useless for diagnosis!
        We penalise mistakes on rare classes more heavily.
    """
    counts = np.zeros(num_classes)
    train_dir = os.path.join(dataset_root, "train")
    classes   = sorted(os.listdir(train_dir))
    for i, cls in enumerate(classes):
        cls_path = os.path.join(train_dir, cls)
        if os.path.isdir(cls_path):
            counts[i] = len(os.listdir(cls_path))
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * num_classes
    print(f"⚖️  Class weights: {dict(zip(classes, weights.round(3)))}")
    return torch.FloatTensor(weights)

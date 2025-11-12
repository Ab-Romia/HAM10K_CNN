import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
import shutil


class HAM10k(Dataset):
    """
    Dataset class for HAM10000 segmentation task

    Args:
        img_dir: Directory containing images
        mask_dir: Directory containing masks
        transform: Transforms to apply to images
        mask_transform: Transforms to apply to masks
    """
    def __init__(self, img_dir, mask_dir, transform=None, mask_transform=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.mask_transform = mask_transform
        self.img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_files[idx])
        mask_path = os.path.join(self.mask_dir, self.img_files[idx].replace('.jpg', '_mask.png'))

        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')

        if self.transform:
            image = self.transform(image)
        if self.mask_transform:
            mask = self.mask_transform(mask)

        return image, mask


class HAM10kClassification(Dataset):
    """
    Dataset class for HAM10000 classification task

    Args:
        img_dir: Directory containing images
        metadata_csv: Path to CSV file with labels
        transform: Transforms to apply to images
    """
    def __init__(self, img_dir, metadata_csv, transform=None):
        self.img_dir = img_dir
        self.df = pd.read_csv(metadata_csv)
        self.transform = transform

        # Create label mapping from one-hot encoded columns
        self.label_map = {col: idx for idx, col in enumerate(['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC'])}

        # Add label_idx column to DataFrame
        self.df['label_idx'] = self.df[['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']].idxmax(axis=1).map(self.label_map)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['image'] + '.jpg')
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(row['label_idx'], dtype=torch.long)
        return image, label


def prepare_data_splits(dataset_path, output_dir='data', test_size=0.2, val_size=0.5, random_state=42):
    """
    Prepare train/val/test splits from HAM10000 dataset

    Args:
        dataset_path: Path to HAM10000 dataset directory containing images/, masks/, and GroundTruth.csv
        output_dir: Directory to save splits
        test_size: Proportion of data for test+val (default 0.2)
        val_size: Proportion of test+val for validation (default 0.5, so 10% of total)
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    # Load labels
    label_path = os.path.join(dataset_path, "GroundTruth.csv")
    labels_df = pd.read_csv(label_path)

    # Create class column from one-hot encoding
    labels_df['class'] = labels_df[['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']].idxmax(axis=1)

    # Split dataset
    train_df, temp_df = train_test_split(labels_df, test_size=test_size, stratify=labels_df['class'], random_state=random_state)
    val_df, test_df = train_test_split(temp_df, test_size=val_size, stratify=temp_df['class'], random_state=random_state)

    # Create output directories
    train_dir = os.path.join(output_dir, 'train')
    val_dir = os.path.join(output_dir, 'val')
    test_dir = os.path.join(output_dir, 'test')

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    # Save metadata
    train_df.to_csv(os.path.join(train_dir, "metadata.csv"), index=False)
    val_df.to_csv(os.path.join(val_dir, "metadata.csv"), index=False)
    test_df.to_csv(os.path.join(test_dir, "metadata.csv"), index=False)

    # Copy images and masks
    images_dir = os.path.join(dataset_path, 'images')
    masks_dir = os.path.join(dataset_path, 'masks')

    for df, split_dir in [(train_df, train_dir), (val_df, val_dir), (test_df, test_dir)]:
        for _, row in df.iterrows():
            img_name = row['image']
            src_img = os.path.join(images_dir, f"{img_name}.jpg")
            src_mask = os.path.join(masks_dir, f"{img_name}_segmentation.png")
            dst_img = os.path.join(split_dir, f"{img_name}.jpg")
            dst_mask = os.path.join(split_dir, f"{img_name}_mask.png")

            if os.path.exists(src_img):
                shutil.copy(src_img, dst_img)
            if os.path.exists(src_mask):
                shutil.copy(src_mask, dst_mask)

    # Resize images and masks to 128x128
    resize_transform = transforms.Resize((128, 128))

    for split_dir in [train_dir, val_dir, test_dir]:
        img_subdir = os.path.join(split_dir, 'images')
        mask_subdir = os.path.join(split_dir, 'masks')
        os.makedirs(img_subdir, exist_ok=True)
        os.makedirs(mask_subdir, exist_ok=True)

        for img_file in os.listdir(split_dir):
            if img_file.endswith('.jpg'):
                img_path = os.path.join(split_dir, img_file)
                mask_path = os.path.join(split_dir, img_file.replace('.jpg', '_mask.png'))

                if os.path.exists(img_path) and os.path.exists(mask_path):
                    img = Image.open(img_path)
                    mask = Image.open(mask_path)
                    img_resized = resize_transform(img)
                    mask_resized = resize_transform(mask)

                    img_resized.save(os.path.join(img_subdir, img_file))
                    mask_resized.save(os.path.join(mask_subdir, img_file.replace('.jpg', '_mask.png')))

                    # Remove original files from split_dir
                    os.remove(img_path)
                    os.remove(mask_path)

    print(f"Data split complete!")
    print(f"Train: {len(train_df)} samples")
    print(f"Val: {len(val_df)} samples")
    print(f"Test: {len(test_df)} samples")

    return train_df, val_df, test_df


def get_dataloaders(data_dir='data', batch_size=32, num_workers=0):
    """
    Get dataloaders for training

    Args:
        data_dir: Directory containing train/val/test splits
        batch_size: Batch size for dataloaders
        num_workers: Number of workers for data loading

    Returns:
        Tuple of (train_loader_class, val_loader_class, train_loader_seg, val_loader_seg)
    """
    # Data augmentation transforms
    data_transforms = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    mask_transform = transforms.ToTensor()

    # Create datasets
    train_dataset_seg = HAM10k(
        os.path.join(data_dir, 'train/images'),
        os.path.join(data_dir, 'train/masks'),
        transform=data_transforms,
        mask_transform=mask_transform
    )
    val_dataset_seg = HAM10k(
        os.path.join(data_dir, 'val/images'),
        os.path.join(data_dir, 'val/masks'),
        transform=data_transforms,
        mask_transform=mask_transform
    )

    train_dataset_class = HAM10kClassification(
        os.path.join(data_dir, 'train'),
        os.path.join(data_dir, 'train/metadata.csv'),
        transform=data_transforms
    )
    val_dataset_class = HAM10kClassification(
        os.path.join(data_dir, 'val'),
        os.path.join(data_dir, 'val/metadata.csv'),
        transform=data_transforms
    )

    # Create dataloaders
    train_loader_class = DataLoader(train_dataset_class, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader_class = DataLoader(val_dataset_class, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    train_loader_seg = DataLoader(train_dataset_seg, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader_seg = DataLoader(val_dataset_seg, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader_class, val_loader_class, train_loader_seg, val_loader_seg

"""
Inference Script for HAM10K Multi-Task Model

This script allows you to:
1. Classify skin lesions into 7 categories
2. Generate segmentation masks for lesions
3. Visualize predictions

Usage:
    python predict.py --image path/to/image.jpg --model path/to/model.pth
"""

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os

from model import MultiTaskModel


# Class names for HAM10K dataset
CLASS_NAMES = {
    0: 'MEL (Melanoma)',
    1: 'NV (Melanocytic nevus)',
    2: 'BCC (Basal cell carcinoma)',
    3: 'AKIEC (Actinic keratoses)',
    4: 'BKL (Benign keratosis)',
    5: 'DF (Dermatofibroma)',
    6: 'VASC (Vascular lesion)'
}


def load_model(model_path, num_classes=7, device='cpu'):
    """Load trained model from checkpoint"""
    model = MultiTaskModel(num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def preprocess_image(image_path, image_size=128):
    """Preprocess image for model input"""
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert('RGB')
    original_image = image.copy()
    image_tensor = transform(image).unsqueeze(0)

    return image_tensor, original_image


def predict(model, image_tensor, device='cpu'):
    """
    Run prediction on image

    Returns:
        class_idx: Predicted class index
        class_name: Predicted class name
        confidence: Prediction confidence
        mask: Segmentation mask
    """
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        # Get both classification and segmentation outputs
        class_logits, seg_mask = model(image_tensor, task='both')

        # Classification
        probs = torch.softmax(class_logits, dim=1)
        confidence, class_idx = torch.max(probs, dim=1)
        class_idx = class_idx.item()
        confidence = confidence.item()
        class_name = CLASS_NAMES[class_idx]

        # Segmentation (threshold at 0.5)
        mask = (seg_mask.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

    return class_idx, class_name, confidence, mask


def denormalize_image(img_tensor):
    """Denormalize image tensor for visualization"""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = img_tensor * std + mean
    img = img.clamp(0, 1)
    return img


def visualize_predictions(original_image, image_tensor, class_name, confidence, mask, save_path=None):
    """Visualize classification and segmentation results"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    axes[0].imshow(original_image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    # Image with mask overlay
    original_np = np.array(original_image.resize((mask.shape[1], mask.shape[0])))
    axes[1].imshow(original_np)
    axes[1].imshow(mask, cmap='Reds', alpha=0.5)
    axes[1].set_title('Segmentation Overlay')
    axes[1].axis('off')

    # Predicted mask only
    axes[2].imshow(mask, cmap='gray')
    axes[2].set_title('Predicted Mask')
    axes[2].axis('off')

    # Add classification result as title
    fig.suptitle(f'Prediction: {class_name} (Confidence: {confidence:.2%})', fontsize=14, fontweight='bold')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")

    plt.show()


def main():
    parser = argparse.ArgumentParser(description='HAM10K Skin Lesion Prediction')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--model', type=str, default='multitask_model.pth', help='Path to model checkpoint')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'], help='Device to use')
    parser.add_argument('--image_size', type=int, default=128, help='Image size for model input')
    parser.add_argument('--save', type=str, default=None, help='Path to save visualization')

    args = parser.parse_args()

    # Check if image exists
    if not os.path.exists(args.image):
        print(f"Error: Image not found at {args.image}")
        return

    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Error: Model not found at {args.model}")
        return

    # Set device
    device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    print(f"Using device: {device}")

    # Load model
    print(f"Loading model from {args.model}...")
    model = load_model(args.model, device=device)

    # Preprocess image
    print(f"Processing image: {args.image}")
    image_tensor, original_image = preprocess_image(args.image, args.image_size)

    # Make prediction
    print("Running prediction...")
    class_idx, class_name, confidence, mask = predict(model, image_tensor, device)

    # Print results
    print("\n" + "="*50)
    print("PREDICTION RESULTS")
    print("="*50)
    print(f"Class: {class_name}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Mask shape: {mask.shape}")
    print("="*50 + "\n")

    # Visualize
    visualize_predictions(original_image, image_tensor, class_name, confidence, mask, args.save)


if __name__ == '__main__':
    main()

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class MultiTaskModel(nn.Module):
    """
    Multi-Task Model for HAM10K Skin Lesion Dataset

    This model performs both:
    1. Segmentation: Predicts lesion masks using U-Net architecture
    2. Classification: Classifies skin lesions into 7 categories

    Architecture:
    - Shared ResNet34 encoder
    - U-Net decoder for segmentation
    - Classification head with adaptive pooling
    """

    def __init__(self, num_classes=7):
        super(MultiTaskModel, self).__init__()

        # Load pretrained ResNet34
        resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)

        # Shared encoder
        self.encoder1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)  # 64 channels
        self.pool1 = resnet.maxpool
        self.encoder2 = resnet.layer1  # 64 channels
        self.encoder3 = resnet.layer2  # 128 channels
        self.encoder4 = resnet.layer3  # 256 channels
        self.encoder5 = resnet.layer4  # 512 channels

        # --- Segmentation decoder (U-Net style with skip connections) ---
        self.upconv5 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.decoder5 = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        self.upconv4 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.decoder4 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.upconv3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decoder3 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.upconv2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.decoder2 = nn.Sequential(
            nn.Conv2d(96, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        self.upconv1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.decoder1 = nn.Sequential(
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

        # --- Classification head ---
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x, task='both'):
        """
        Forward pass

        Args:
            x: Input tensor (B, 3, H, W)
            task: 'seg' for segmentation only, 'class' for classification only,
                  'both' for both tasks

        Returns:
            If task='seg': segmentation output (B, 1, H, W)
            If task='class': classification logits (B, num_classes)
            If task='both': tuple (classification_logits, segmentation_output)
        """
        # Shared encoder
        e1 = self.encoder1(x)  # 64 channels
        e2 = self.encoder2(self.pool1(e1))  # 64 channels
        e3 = self.encoder3(e2)  # 128 channels
        e4 = self.encoder4(e3)  # 256 channels
        e5 = self.encoder5(e4)  # 512 channels

        # Segmentation decoder (U-Net style with skip connections)
        d5 = self.upconv5(e5)
        if d5.size() != e4.size():
            e4 = F.interpolate(e4, size=d5.shape[2:], mode='bilinear', align_corners=False)
        d5 = self.decoder5(torch.cat([d5, e4], dim=1))

        d4 = self.upconv4(d5)
        if d4.size() != e3.size():
            e3 = F.interpolate(e3, size=d4.shape[2:], mode='bilinear', align_corners=False)
        d4 = self.decoder4(torch.cat([d4, e3], dim=1))

        d3 = self.upconv3(d4)
        if d3.size() != e2.size():
            e2 = F.interpolate(e2, size=d3.shape[2:], mode='bilinear', align_corners=False)
        d3 = self.decoder3(torch.cat([d3, e2], dim=1))

        d2 = self.upconv2(d3)
        if d2.size() != e1.size():
            e1 = F.interpolate(e1, size=d2.shape[2:], mode='bilinear', align_corners=False)
        d2 = self.decoder2(torch.cat([d2, e1], dim=1))

        d1 = self.upconv1(d2)
        seg_out = self.decoder1(d1)

        # Classification
        class_out = self.classifier(e5)

        # Return based on task
        if task == 'seg':
            return seg_out
        elif task == 'class':
            return class_out
        return class_out, seg_out


class UNet(nn.Module):
    """
    Standalone U-Net model for segmentation
    Uses ResNet34 as encoder backbone
    """

    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()

        # Encoder using ResNet34 as base
        resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        self.encoder1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)  # 64 channels
        self.pool1 = resnet.maxpool
        self.encoder2 = resnet.layer1  # 64 channels
        self.encoder3 = resnet.layer2  # 128 channels
        self.encoder4 = resnet.layer3  # 256 channels
        self.encoder5 = resnet.layer4  # 512 channels

        # Decoder with skip connections
        self.upconv5 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.decoder5 = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        self.upconv4 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.decoder4 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.upconv3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decoder3 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.upconv2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.decoder2 = nn.Sequential(
            nn.Conv2d(96, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        self.upconv1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.decoder1 = nn.Sequential(
            nn.Conv2d(16, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Encoder
        e1 = self.encoder1(x)  # 64 channels, 1/2 resolution
        e2 = self.encoder2(self.pool1(e1))  # 64 channels, 1/4 resolution
        e3 = self.encoder3(e2)  # 128 channels, 1/8 resolution
        e4 = self.encoder4(e3)  # 256 channels, 1/16 resolution
        e5 = self.encoder5(e4)  # 512 channels, 1/32 resolution

        # Decoder with skip connections
        d5 = self.upconv5(e5)  # 256 channels, 1/16 resolution
        d5 = torch.cat([d5, e4], dim=1)  # Skip connection
        d5 = self.decoder5(d5)

        d4 = self.upconv4(d5)  # 128 channels, 1/8 resolution
        d4 = torch.cat([d4, e3], dim=1)  # Skip connection
        d4 = self.decoder4(d4)

        d3 = self.upconv3(d4)  # 64 channels, 1/4 resolution
        d3 = torch.cat([d3, e2], dim=1)  # Skip connection
        d3 = self.decoder3(d3)

        d2 = self.upconv2(d3)  # 32 channels, 1/2 resolution
        d2 = torch.cat([d2, e1], dim=1)  # Skip connection
        d2 = self.decoder2(d2)

        d1 = self.upconv1(d2)  # 16 channels, original resolution
        out = self.decoder1(d1)  # 1 channel, original resolution

        return out


class CNNClassifier(nn.Module):
    """
    Standalone CNN classifier for skin lesion classification
    Simple CNN with 4 convolutional blocks
    """

    def __init__(self, num_classes=7):
        super(CNNClassifier, self).__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # -> 64x64

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # -> 32x32

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # -> 16x16

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # -> 8x8
        )

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x

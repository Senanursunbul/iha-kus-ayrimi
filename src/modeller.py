"""
Faz 2 derin öğrenme modelleri:
  - sifirdan_cnn     : 4 bloklu özel hafif CNN (ön eğitimsiz referans)
  - resnet50         : ImageNet ön eğitimli ResNet-50
  - efficientnet_b0  : ImageNet ön eğitimli EfficientNet-B0
  - mobilenet_v3     : ImageNet ön eğitimli MobileNetV3-Large
"""
import torch.nn as nn
from torchvision import models


class SifirdanCNN(nn.Module):
    """4 adet Conv-BatchNorm-ReLU-MaxPool bloğu + GlobalAvgPool + Dropout + Linear çıkış."""

    def __init__(self, sinif_sayisi=2):
        super().__init__()
        self.ozellikler = nn.Sequential(
            # 224 -> 112
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # 112 -> 56
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # 56 -> 28
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # 28 -> 14
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.havuz = nn.AdaptiveAvgPool2d((1, 1))
        self.siniflandirici = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, sinif_sayisi),
        )

    def forward(self, x):
        x = self.ozellikler(x)
        x = self.havuz(x)
        return self.siniflandirici(x)


def model_olustur(model_adi, sinif_sayisi=2, on_egitimli=True):
    """Seçilen mimariyi oluşturur ve döndürür."""
    if model_adi == "sifirdan_cnn":
        return SifirdanCNN(sinif_sayisi=sinif_sayisi)

    if model_adi == "resnet50":
        agirlik = models.ResNet50_Weights.IMAGENET1K_V2 if on_egitimli else None
        m = models.resnet50(weights=agirlik)
        m.fc = nn.Linear(m.fc.in_features, sinif_sayisi)
        return m

    if model_adi == "efficientnet_b0":
        agirlik = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if on_egitimli else None
        m = models.efficientnet_b0(weights=agirlik)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, sinif_sayisi)
        return m

    if model_adi == "mobilenet_v3":
        agirlik = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if on_egitimli else None
        m = models.mobilenet_v3_large(weights=agirlik)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, sinif_sayisi)
        return m

    raise ValueError(f"Bilinmeyen model: {model_adi}")


def parametre_sayisi(model):
    toplam = sum(p.numel() for p in model.parameters())
    egitilebilir = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return toplam, egitilebilir

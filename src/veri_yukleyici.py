"""
Veri yükleme ve deney bölünme (Birleşik ve Leave-One-Dataset-Out) yardımcıları.
rapor_ciktilari/ayrim_listesi.csv dosyasını temel alır.
"""
import os
import random
from collections import Counter, defaultdict
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_YOLU = os.path.join(PROJE_KOKU, "rapor_ciktilari", "ayrim_listesi.csv")

SINIF_NO = {"bird": 0, "drone": 1}
IMAGENET_ORT = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def dosya_yolunu_coz(csv_yolu_str):
    """ayrim_listesi.csv'deki göreli yolu (../data/...) mutlak yola çevirir."""
    temiz = csv_yolu_str.replace("\\", "/")
    if temiz.startswith("../"):
        temiz = temiz[3:]
    return os.path.normpath(os.path.join(PROJE_KOKU, temiz))


def deney_tablosu_getir(duzen="birlesik", seed=42):
    """
    Deney düzenine göre (train_df, valid_df, test_df) döndürür.
    duzen:
      - 'birlesik': ayrim_listesi.csv içindeki stratifiye grup bölmesi (train/valid/test)
      - 'lodo_vs1': VS2 + VS3 ile eğitim/doğrulama, VS1 tamamen dışarıda test
      - 'lodo_vs2': VS1 + VS3 ile eğitim/doğrulama, VS2 tamamen dışarıda test
      - 'lodo_vs3': VS1 + VS2 ile eğitim/doğrulama, VS3 tamamen dışarıda test
    """
    df = pd.read_csv(CSV_YOLU)
    df["tam_yol"] = df["dosya"].apply(dosya_yolunu_coz)
    df["etiket"] = df["sinif"].map(SINIF_NO)

    if duzen == "birlesik":
        return (
            df[df["bolum"] == "train"].reset_index(drop=True),
            df[df["bolum"] == "valid"].reset_index(drop=True),
            df[df["bolum"] == "test"].reset_index(drop=True),
        )

    lodo_harita = {
        "lodo_vs1": "veri_seti_1",
        "lodo_vs2": "veri_seti_2",
        "lodo_vs3": "veri_seti_3",
    }
    if duzen not in lodo_harita:
        raise ValueError(f"Geçersiz düzen: {duzen}. Seçenekler: birlesik, lodo_vs1, lodo_vs2, lodo_vs3")

    test_vs = lodo_harita[duzen]
    test_df = df[df["veri_seti"] == test_vs].reset_index(drop=True)
    # Test veri setiyle ortak video grubu paylaşan nadir eğitim örnekleri varsa sızıntıyı sıfırlamak için çıkar
    test_gruplari = set(test_df["grup"].unique())
    havuz_df = df[(df["veri_seti"] != test_vs) & (~df["grup"].isin(test_gruplari))].reset_index(drop=True)

    # Havuzu grup bazlı ve stratifiye biçimde %90 train / %10 valid olarak böl
    rng = random.Random(seed)
    grup_katman = defaultdict(Counter)
    katman_toplam = Counter()
    for _, row in havuz_df.iterrows():
        k = (row["veri_seti"], row["sinif"])
        grup_katman[row["grup"]][k] += 1
        katman_toplam[k] += 1

    gruplar_sirali = sorted(
        [(sum(c.values()), rng.random(), g) for g, c in grup_katman.items()],
        reverse=True,
    )
    hedef = {"train": 0.9, "valid": 0.1}
    katman_bolum = {"train": Counter(), "valid": Counter()}
    grup_bolumu = {}
    for _, _, g in gruplar_sirali:
        en_iyi = "train"
        en_skor = -1e18
        for b in ["train", "valid"]:
            skor = 0.0
            for k, adet in grup_katman[g].items():
                h_adet = katman_toplam[k] * hedef[b]
                eksik = (h_adet - katman_bolum[b][k]) / max(h_adet, 1.0)
                tasma = max(0.0, (katman_bolum[b][k] + adet - h_adet) / max(h_adet, 1.0))
                skor += adet * (eksik - 2.0 * tasma)
            if skor > en_skor:
                en_skor = skor
                en_iyi = b
        grup_bolumu[g] = en_iyi
        for k, adet in grup_katman[g].items():
            katman_bolum[en_iyi][k] += adet

    bolum_serisi = havuz_df["grup"].map(grup_bolumu)
    train_df = havuz_df[bolum_serisi == "train"].reset_index(drop=True)
    valid_df = havuz_df[bolum_serisi == "valid"].reset_index(drop=True)
    return train_df, valid_df, test_df


class IhaKusDataset(Dataset):
    """PyTorch Dataset: ayrim_listesi DataFrame'inden 224x224 RGB görselleri yükler."""

    def __init__(self, df, transform=None):
        self.yollar = df["tam_yol"].tolist()
        self.etiketler = df["etiket"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.yollar)

    def __getitem__(self, idx):
        with Image.open(self.yollar[idx]) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
        return img, self.etiketler[idx]


def donusumleri_getir():
    """Eğitim için veri artırma + ImageNet normalizasyonu; valid/test için yalnızca normalizasyon."""
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_ORT, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_ORT, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


def yukleyicileri_getir(duzen="birlesik", batch_size=32, num_workers=2, seed=42):
    """(train_loader, valid_loader, test_loader, train_df, valid_df, test_df) döndürür."""
    train_df, valid_df, test_df = deney_tablosu_getir(duzen=duzen, seed=seed)
    train_tf, eval_tf = donusumleri_getir()

    pin = torch.cuda.is_available()
    kalici = num_workers > 0
    train_loader = DataLoader(
        IhaKusDataset(train_df, transform=train_tf),
        batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin, persistent_workers=kalici,
    )
    valid_loader = DataLoader(
        IhaKusDataset(valid_df, transform=eval_tf),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin, persistent_workers=kalici,
    )
    test_loader = DataLoader(
        IhaKusDataset(test_df, transform=eval_tf),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin, persistent_workers=kalici,
    )
    return train_loader, valid_loader, test_loader, train_df, valid_df, test_df

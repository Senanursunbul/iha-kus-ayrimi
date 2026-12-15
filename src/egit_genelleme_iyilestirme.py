"""
Alan-Genelleme İyileştirme Deneyi (Domain-Generalization Augmentation + Label Smoothing).
Faz 1 Raporu Bölüm 7.2'de öngörülen ve Faz 2 Grad-CAM / bulanıklık analizinde tespit edilen
çözünürlük, ölçek ve arka plan kestirmesi sorunlarına karşı MobileNetV3-Large üzerinde uygulanır.
"""
import argparse
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from veri_yukleyici import (
    PROJE_KOKU,
    IhaKusDataset,
    deney_tablosu_getir,
    IMAGENET_ORT,
    IMAGENET_STD,
)
from modeller import model_olustur
from metrikler import metrikleri_hesapla, karisiklik_matrisi_ciz, roc_egri_ciz, sonuc_kaydet
from egit_derin import tohum_sabitle, degerlendir, egitim_egri_ciz


def guclu_donusumler():
    """Bulanıklık, ölçek, renk ve arka plan kestirmesini kıran alan-genelleme artırımı."""
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.5, 2.5))], p=0.45),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.05),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_ORT, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_ORT, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


def egit_dg(duzen="lodo_vs2", epoch_sayisi=15, batch_size=64, lr=1.5e-4, sabir=4, num_workers=2, seed=42):
    tohum_sabitle(seed)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[mobilenet_v3_dg | {duzen}] Cihaz: {cihaz}")

    train_df, valid_df, test_df = deney_tablosu_getir(duzen=duzen, seed=seed)
    train_tf, eval_tf = guclu_donusumler()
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

    n_kus = int((train_df["etiket"] == 0).sum())
    n_iha = int((train_df["etiket"] == 1).sum())
    toplam = n_kus + n_iha
    agirliklar = torch.tensor([toplam / (2.0 * n_kus), toplam / (2.0 * n_iha)], dtype=torch.float32, device=cihaz)
    kayip_fn = nn.CrossEntropyLoss(weight=agirliklar, label_smoothing=0.1)

    model = model_olustur("mobilenet_v3", sinif_sayisi=2, on_egitimli=True).to(cihaz)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    zamanlayici = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epoch_sayisi)
    olcekleyici = torch.amp.GradScaler("cuda", enabled=(cihaz.type == "cuda"))

    model_klasor = os.path.join(PROJE_KOKU, "models", "genelleme_iyilestirme", duzen)
    os.makedirs(model_klasor, exist_ok=True)
    en_iyi_yol = os.path.join(model_klasor, "mobilenet_v3_dg_best.pt")

    gecmis = []
    en_iyi_f1 = -1.0
    sabir_sayaci = 0
    t0 = time.time()

    for epoch in range(1, epoch_sayisi + 1):
        model.train()
        tr_kayip = 0.0
        n_ornek = 0
        for x, y in tqdm(train_loader, desc=f"DG Epoch {epoch}/{epoch_sayisi}", leave=False):
            x = x.to(cihaz, non_blocking=True)
            y = y.to(cihaz, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
                cikis = model(x)
                kayip = kayip_fn(cikis, y)
            olcekleyici.scale(kayip).backward()
            olcekleyici.step(optim)
            olcekleyici.update()
            tr_kayip += kayip.item() * x.size(0)
            n_ornek += x.size(0)
        zamanlayici.step()
        train_loss = tr_kayip / max(n_ornek, 1)
        valid_res, _, _ = degerlendir(model, valid_loader, kayip_fn, cihaz)
        gecmis.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "valid_loss": valid_res["loss"],
            "valid_f1": valid_res["f1"],
            "valid_auc": valid_res["roc_auc"],
            "valid_far": valid_res["far"],
        })
        print(
            f"  Epoch {epoch:02d}/{epoch_sayisi} | TrLoss={train_loss:.4f} | "
            f"VaLoss={valid_res['loss']:.4f} | VaF1={valid_res['f1']:.4f} | "
            f"VaAUC={valid_res['roc_auc']:.4f} | VaFAR={valid_res['far']:.4f}"
        )
        if valid_res["f1"] > en_iyi_f1:
            en_iyi_f1 = valid_res["f1"]
            sabir_sayaci = 0
            torch.save(model.state_dict(), en_iyi_yol)
        else:
            sabir_sayaci += 1
            if sabir_sayaci >= sabir:
                print(f"  Early Stopping (epoch {epoch}, en iyi VaF1={en_iyi_f1:.4f}).")
                break

    sure_sn = round(time.time() - t0, 1)
    model.load_state_dict(torch.load(en_iyi_yol, map_location=cihaz, weights_only=True))
    valid_sonuc, _, _ = degerlendir(model, valid_loader, kayip_fn, cihaz)
    test_sonuc, y_test, test_prob = degerlendir(model, test_loader, kayip_fn, cihaz)

    print(
        f"[TEST | mobilenet_v3_dg | {duzen}] "
        f"Acc={test_sonuc['accuracy']:.4f} | Prec={test_sonuc['precision']:.4f} | "
        f"Rec={test_sonuc['recall']:.4f} | F1={test_sonuc['f1']:.4f} | "
        f"AUC={test_sonuc['roc_auc']:.4f} | FAR={test_sonuc['far']:.4f} ({sure_sn}s)"
    )

    cikti_klasor = os.path.join(PROJE_KOKU, "rapor_ciktilari", "faz2", "genelleme_iyilestirme", duzen, "mobilenet_v3_dg")
    os.makedirs(cikti_klasor, exist_ok=True)
    ozet = {
        "model": "mobilenet_v3_dg",
        "duzen": duzen,
        "iyilestirmeler": ["RandomResizedCrop(0.65-1.0)", "GaussianBlur(p=0.45)", "RandomGrayscale(p=0.2)", "ColorJitter", "RandomErasing(p=0.2)", "LabelSmoothing(0.1)", "WeightDecay(1e-2)", "LR(1.5e-4)"],
        "epoch_tamamlanan": len(gecmis),
        "sure_sn": sure_sn,
        "valid": valid_sonuc,
        "test": test_sonuc,
        "gecmis": gecmis,
    }
    sonuc_kaydet(ozet, os.path.join(cikti_klasor, "sonuc.json"))

    tahmin_df = test_df[["dosya", "veri_seti", "sinif", "etiket_turu", "alan_orani", "kisa_kenar_px", "etiket"]].copy()
    tahmin_df["olasilik_iha"] = test_prob
    tahmin_df["tahmin"] = (test_prob >= 0.5).astype(int)
    tahmin_df.to_csv(os.path.join(cikti_klasor, "test_tahminleri.csv"), index=False)

    karisiklik_matrisi_ciz(test_sonuc, f"MobileNetV3-DG ({duzen}) - Karışıklık Matrisi", os.path.join(cikti_klasor, "karisiklik_matrisi.png"))
    roc_egri_ciz(y_test, test_prob, f"MobileNetV3-DG ({duzen}) - ROC Eğrisi", os.path.join(cikti_klasor, "roc_egrisi.png"))
    egitim_egri_ciz(gecmis, f"MobileNetV3-DG ({duzen})", os.path.join(cikti_klasor, "egitim_egrisi.png"))
    return ozet


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--duzen", default="lodo_vs2", choices=["lodo_vs1", "lodo_vs2", "lodo_vs3"])
    parser.add_argument("--epoch", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()
    egit_dg(duzen=args.duzen, epoch_sayisi=args.epoch, batch_size=args.batch_size)

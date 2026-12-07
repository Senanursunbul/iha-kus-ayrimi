"""
Derin öğrenme modelleri için ortak eğitim ve değerlendirme betiği:
  - sifirdan_cnn, resnet50, efficientnet_b0, mobilenet_v3
Özellikler:
  - CUDA + Automatic Mixed Precision (FP16) hızlandırma
  - Sınıf dengesizliği için ters-frekans ağırlıklı CrossEntropyLoss
  - AdamW + CosineAnnealingLR + Early Stopping (doğrulama F1 takibi)
  - Tüm metrikler (Accuracy, Precision, Recall, F1, ROC-AUC, FAR), ROC & Karışıklık Matrisi,
    eğitim geçmişi ve test tahminlerinin kaydedilmesi.
"""
import argparse
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from veri_yukleyici import PROJE_KOKU, yukleyicileri_getir
from modeller import model_olustur, parametre_sayisi
from metrikler import metrikleri_hesapla, karisiklik_matrisi_ciz, roc_egri_ciz, sonuc_kaydet


def tohum_sabitle(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def degerlendir(model, loader, kayip_fn, cihaz):
    model.eval()
    toplam_kayip = 0.0
    tum_gercek = []
    tum_olasilik = []
    for x, y in loader:
        x = x.to(cihaz, non_blocking=True)
        y = y.to(cihaz, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
            cikis = model(x)
            kayip = kayip_fn(cikis, y)
        olasilik = torch.softmax(cikis.float(), dim=1)[:, 1]
        toplam_kayip += kayip.item() * x.size(0)
        tum_gercek.extend(y.cpu().numpy().tolist())
        tum_olasilik.extend(olasilik.cpu().numpy().tolist())
    ort_kayip = toplam_kayip / max(len(tum_gercek), 1)
    metrik = metrikleri_hesapla(tum_gercek, tum_olasilik)
    metrik["loss"] = float(ort_kayip)
    return metrik, np.asarray(tum_gercek), np.asarray(tum_olasilik)


def egitim_egri_ciz(gecmis, baslik, kayit_yolu):
    epochlar = [g["epoch"] for g in gecmis]
    os.makedirs(os.path.dirname(kayit_yolu), exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochlar, [g["train_loss"] for g in gecmis], label="Train Loss")
    plt.plot(epochlar, [g["valid_loss"] for g in gecmis], label="Valid Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title(f"{baslik} - Kayıp"); plt.legend(); plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochlar, [g["valid_f1"] for g in gecmis], label="Valid F1")
    plt.plot(epochlar, [g["valid_far"] for g in gecmis], label="Valid FAR")
    plt.xlabel("Epoch"); plt.ylabel("Oran"); plt.title(f"{baslik} - F1 & FAR"); plt.legend(); plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(kayit_yolu, dpi=150)
    plt.close()


def egit(
    model_adi,
    duzen="birlesik",
    epoch_sayisi=20,
    batch_size=32,
    lr=None,
    sabir=5,
    num_workers=2,
    seed=42,
):
    tohum_sabitle(seed)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{model_adi} | {duzen}] Cihaz: {cihaz}" + (f" ({torch.cuda.get_device_name(0)})" if cihaz.type == "cuda" else ""))

    train_loader, valid_loader, test_loader, train_df, valid_df, test_df = yukleyicileri_getir(
        duzen=duzen, batch_size=batch_size, num_workers=num_workers, seed=seed
    )
    print(f"  Veri: train={len(train_df)}, valid={len(valid_df)}, test={len(test_df)}")

    # Sınıf ağırlıkları (ters frekans)
    n_kus = int((train_df["etiket"] == 0).sum())
    n_iha = int((train_df["etiket"] == 1).sum())
    toplam = n_kus + n_iha
    agirliklar = torch.tensor([toplam / (2.0 * n_kus), toplam / (2.0 * n_iha)], dtype=torch.float32, device=cihaz)
    kayip_fn = nn.CrossEntropyLoss(weight=agirliklar)

    model = model_olustur(model_adi, sinif_sayisi=2, on_egitimli=(model_adi != "sifirdan_cnn")).to(cihaz)
    tot_p, egit_p = parametre_sayisi(model)

    if lr is None:
        lr = 1e-3 if model_adi == "sifirdan_cnn" else 3e-4

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    zamanlayici = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epoch_sayisi)
    olcekleyici = torch.amp.GradScaler("cuda", enabled=(cihaz.type == "cuda"))

    model_klasor = os.path.join(PROJE_KOKU, "models", duzen)
    os.makedirs(model_klasor, exist_ok=True)
    en_iyi_yol = os.path.join(model_klasor, f"{model_adi}_best.pt")

    gecmis = []
    en_iyi_f1 = -1.0
    sabir_sayaci = 0
    t0 = time.time()

    for epoch in range(1, epoch_sayisi + 1):
        model.train()
        train_kayip_toplam = 0.0
        ornek_sayisi = 0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{epoch_sayisi}", leave=False):
            x = x.to(cihaz, non_blocking=True)
            y = y.to(cihaz, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
                cikis = model(x)
                kayip = kayip_fn(cikis, y)
            olcekleyici.scale(kayip).backward()
            olcekleyici.step(optim)
            olcekleyici.update()
            train_kayip_toplam += kayip.item() * x.size(0)
            ornek_sayisi += x.size(0)

        zamanlayici.step()
        train_loss = train_kayip_toplam / max(ornek_sayisi, 1)
        valid_res, _, _ = degerlendir(model, valid_loader, kayip_fn, cihaz)

        gecmis.append({
            "epoch": epoch,
            "lr": float(optim.param_groups[0]["lr"]),
            "train_loss": float(train_loss),
            "valid_loss": valid_res["loss"],
            "valid_f1": valid_res["f1"],
            "valid_auc": valid_res["roc_auc"],
            "valid_far": valid_res["far"],
        })
        print(
            f"  Epoch {epoch:02d}/{epoch_sayisi} | "
            f"TrLoss={train_loss:.4f} | VaLoss={valid_res['loss']:.4f} | "
            f"VaF1={valid_res['f1']:.4f} | VaAUC={valid_res['roc_auc']:.4f} | VaFAR={valid_res['far']:.4f}"
        )

        if valid_res["f1"] > en_iyi_f1:
            en_iyi_f1 = valid_res["f1"]
            sabir_sayaci = 0
            torch.save(model.state_dict(), en_iyi_yol)
        else:
            sabir_sayaci += 1
            if sabir_sayaci >= sabir:
                print(f"  Early Stopping tetiklendi (epoch {epoch}, en iyi VaF1={en_iyi_f1:.4f}).")
                break

    sure_sn = round(time.time() - t0, 1)

    # En iyi ağırlıklarla test değerlendirmesi
    model.load_state_dict(torch.load(en_iyi_yol, map_location=cihaz, weights_only=True))
    valid_sonuc, _, _ = degerlendir(model, valid_loader, kayip_fn, cihaz)
    test_sonuc, y_test, test_prob = degerlendir(model, test_loader, kayip_fn, cihaz)

    print(
        f"[TEST | {model_adi} | {duzen}] "
        f"Acc={test_sonuc['accuracy']:.4f} | Prec={test_sonuc['precision']:.4f} | "
        f"Rec={test_sonuc['recall']:.4f} | F1={test_sonuc['f1']:.4f} | "
        f"AUC={test_sonuc['roc_auc']:.4f} | FAR={test_sonuc['far']:.4f} ({sure_sn}s)"
    )

    cikti_klasor = os.path.join(PROJE_KOKU, "rapor_ciktilari", "faz2", duzen, model_adi)
    os.makedirs(cikti_klasor, exist_ok=True)

    ozet = {
        "model": model_adi,
        "duzen": duzen,
        "parametre_sayisi": int(tot_p),
        "egitilebilir_parametre": int(egit_p),
        "epoch_tamamlanan": len(gecmis),
        "batch_size": batch_size,
        "lr": lr,
        "sure_sn": sure_sn,
        "cihaz": str(cihaz),
        "valid": valid_sonuc,
        "test": test_sonuc,
        "gecmis": gecmis,
    }
    sonuc_kaydet(ozet, os.path.join(cikti_klasor, "sonuc.json"))

    tahmin_df = test_df[["dosya", "veri_seti", "sinif", "etiket_turu", "alan_orani", "kisa_kenar_px", "etiket"]].copy()
    tahmin_df["olasilik_iha"] = test_prob
    tahmin_df["tahmin"] = (test_prob >= 0.5).astype(int)
    tahmin_df.to_csv(os.path.join(cikti_klasor, "test_tahminleri.csv"), index=False)

    karisiklik_matrisi_ciz(
        test_sonuc,
        f"{model_adi} ({duzen}) - Karışıklık Matrisi",
        os.path.join(cikti_klasor, "karisiklik_matrisi.png"),
    )
    roc_egri_ciz(
        y_test,
        test_prob,
        f"{model_adi} ({duzen}) - ROC Eğrisi",
        os.path.join(cikti_klasor, "roc_egrisi.png"),
    )
    egitim_egri_ciz(
        gecmis,
        f"{model_adi} ({duzen})",
        os.path.join(cikti_klasor, "egitim_egrisi.png"),
    )
    return ozet


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Derin öğrenme modeli eğitimi")
    parser.add_argument("--model", required=True, choices=["sifirdan_cnn", "resnet50", "efficientnet_b0", "mobilenet_v3"])
    parser.add_argument("--duzen", default="birlesik", choices=["birlesik", "lodo_vs1", "lodo_vs2", "lodo_vs3"])
    parser.add_argument("--epoch", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--sabir", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    egit(
        model_adi=args.model,
        duzen=args.duzen,
        epoch_sayisi=args.epoch,
        batch_size=args.batch_size,
        lr=args.lr,
        sabir=args.sabir,
        num_workers=args.num_workers,
        seed=args.seed,
    )

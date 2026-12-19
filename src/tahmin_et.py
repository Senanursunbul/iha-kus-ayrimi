"""
Canlı Tahmin ve Grad-CAM Demo Betiği (Sunum ve Hızlı Test İçin).
VS Code'da sağ üstteki Çalıştır (Run) butonuna basmanız yeterlidir:
  - Pencere açılıp bilgisayarınızdan herhangi bir Kuş veya İHA fotoğrafı seçmenizi ister.
  - Seçim iptal edilirse test kümesinden rastgele bir örnek seçer.
  - Eğitilmiş MobileNetV3-Large (veya ResNet-50) ile İHA/Kuş olasılığını ve Grad-CAM ısı haritasını gösterir.
"""
import argparse
import os
import random
import sys
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

from veri_yukleyici import PROJE_KOKU, dosya_yolunu_coz, IMAGENET_ORT, IMAGENET_STD
from modeller import model_olustur
from analiz_ve_gradcam import GradCAM, gradcam_bindirme


def fotograf_sec():
    """Kullanıcıdan dosya seçme penceresiyle görsel seçmesini ister; iptalde testten rastgele alır."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        baslangic = os.path.join(PROJE_KOKU, "data", "model_verisi", "test")
        if not os.path.exists(baslangic):
            baslangic = PROJE_KOKU
        secilen = filedialog.askopenfilename(
            title="Test etmek istediğiniz Kuş veya İHA fotoğrafını seçin",
            initialdir=baslangic,
            filetypes=[("Görseller", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        root.destroy()
        if secilen:
            return secilen
    except Exception:
        pass

    # İptal edildiyse test kümesinden rastgele bir görsel seç
    csv_yolu = os.path.join(PROJE_KOKU, "rapor_ciktilari", "ayrim_listesi.csv")
    df = pd.read_csv(csv_yolu)
    test_df = df[df["bolum"] == "test"]
    ornek = test_df.sample(1).iloc[0]
    print(f"Fotoğraf seçilmedi; test kümesinden rastgele örnek alındı (gerçek sınıf: {ornek['sinif']}).")
    return dosya_yolunu_coz(ornek["dosya"])


def tahmin_yap(resim_yolu, model_adi="mobilenet_v3", goster=True):
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agirlik_yolu = os.path.join(PROJE_KOKU, "models", "birlesik", f"{model_adi}_best.pt")
    if not os.path.exists(agirlik_yolu):
        raise FileNotFoundError(f"Model ağırlığı bulunamadı: {agirlik_yolu}")

    model = model_olustur(model_adi, sinif_sayisi=2, on_egitimli=False).to(cihaz)
    model.load_state_dict(torch.load(agirlik_yolu, map_location=cihaz, weights_only=True))
    model.eval()

    hedef_katman = model.features[-1] if model_adi in ("mobilenet_v3", "efficientnet_b0") else (
        model.layer4[-1] if model_adi == "resnet50" else model.ozellikler[-2]
    )
    gcam = GradCAM(model, hedef_katman)

    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_ORT, std=IMAGENET_STD),
    ])

    pil_img = Image.open(resim_yolu).convert("RGB")
    x_t = eval_tf(pil_img).unsqueeze(0).to(cihaz)
    cam, prob_iha = gcam.uret(x_t, hedef_sinif=1)
    gcam.kapat()

    prob_kus = 1.0 - prob_iha
    tahmin_str = "İHA (Drone)" if prob_iha >= 0.5 else "KUŞ (Bird)"
    guven = max(prob_iha, prob_kus) * 100.0

    print("\n" + "=" * 55)
    print(f"Dosya   : {resim_yolu}")
    print(f"Model   : {model_adi} (cihaz: {cihaz})")
    print(f"Tahmin  : {tahmin_str}  (Güven: %{guven:.2f})")
    print(f"Olasılık: İHA = %{prob_iha*100:.2f} | Kuş = %{prob_kus*100:.2f}")
    print("=" * 55)

    bindirme = gradcam_bindirme(pil_img, cam, alpha=0.45)
    kayit_yolu = os.path.join(PROJE_KOKU, "rapor_ciktilari", "faz2", "ozet", "son_canli_tahmin.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
    axes[0].imshow(pil_img.resize((224, 224)))
    axes[0].set_title("Giriş Görüntüsü (224×224)")
    axes[0].axis("off")

    axes[1].imshow(bindirme)
    axes[1].set_title(f"Grad-CAM | Tahmin: {tahmin_str} (%{guven:.1f})")
    axes[1].axis("off")

    plt.suptitle(f"Canlı İHA–Kuş Tespiti ({model_adi})", fontsize=12)
    plt.tight_layout()
    plt.savefig(kayit_yolu, dpi=150)
    print(f"Görsel kaydedildi: {kayit_yolu}")
    if goster:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tek görsel için canlı İHA/Kuş tahmini + Grad-CAM")
    parser.add_argument("--resim", default=None, help="Test edilecek görsel yolu (boş bırakılırsa pencere açılır)")
    parser.add_argument("--model", default="mobilenet_v3", choices=["mobilenet_v3", "efficientnet_b0", "resnet50", "sifirdan_cnn"])
    parser.add_argument("--gosterme", action="store_true", help="Pencere açmadan yalnızca dosyaya kaydet")
    args = parser.parse_args()

    yol = args.resim if args.resim else fotograf_sec()
    tahmin_yap(yol, model_adi=args.model, goster=(not args.gosterme))

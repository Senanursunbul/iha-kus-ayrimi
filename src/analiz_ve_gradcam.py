"""
Faz 2 Toplu Sonuç Analizi, Hata/Yanlış Alarm (FAR) Görsel Koşul Analizi ve Grad-CAM Görselleştirmesi.
Çıktılar: rapor_ciktilari/faz2/ozet/
"""
import json
import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from veri_yukleyici import PROJE_KOKU, dosya_yolunu_coz, IMAGENET_ORT, IMAGENET_STD
from modeller import model_olustur

FAZ2_KOK = os.path.join(PROJE_KOKU, "rapor_ciktilari", "faz2")
OZET_KLASOR = os.path.join(FAZ2_KOK, "ozet")
os.makedirs(OZET_KLASOR, exist_ok=True)

DUZENLER = ["birlesik", "lodo_vs1", "lodo_vs2", "lodo_vs3"]
MODELLER = ["hog_svm", "sifirdan_cnn", "mobilenet_v3", "efficientnet_b0", "resnet50"]
MODEL_ETIKET = {
    "hog_svm": "HOG+SVM",
    "sifirdan_cnn": "Sıfırdan CNN",
    "mobilenet_v3": "MobileNetV3",
    "efficientnet_b0": "EfficientNet-B0",
    "resnet50": "ResNet-50",
}
DUZEN_ETIKET = {
    "birlesik": "Birleşik",
    "lodo_vs1": "LODO (VS1 Test)",
    "lodo_vs2": "LODO (VS2 Test)",
    "lodo_vs3": "LODO (VS3 Test)",
}


def tum_sonuclari_topla():
    satirlar = []
    for d in DUZENLER:
        for m in MODELLER:
            yol = os.path.join(FAZ2_KOK, d, m, "sonuc.json")
            if not os.path.exists(yol):
                continue
            with open(yol, encoding="utf-8") as f:
                veri = json.load(f)
            t = veri["test"]
            satirlar.append({
                "duzen": d,
                "duzen_adi": DUZEN_ETIKET[d],
                "model": m,
                "model_adi": MODEL_ETIKET[m],
                "n_test": t["n_ornek"],
                "accuracy": round(t["accuracy"], 4),
                "precision": round(t["precision"], 4),
                "recall": round(t["recall"], 4),
                "f1": round(t["f1"], 4),
                "roc_auc": round(t["roc_auc"], 4),
                "far": round(t["far"], 4),
                "tn": t["tn"],
                "fp": t["fp"],
                "fn": t["fn"],
                "tp": t["tp"],
                "sure_sn": veri.get("sure_sn", None),
            })
    df = pd.DataFrame(satirlar)
    df.to_csv(os.path.join(OZET_KLASOR, "tum_sonuclar.csv"), index=False)

    # LODO ortalamaları
    lodo_df = df[df["duzen"].str.startswith("lodo_")]
    lodo_ozet = (
        lodo_df.groupby(["model", "model_adi"], sort=False)[["accuracy", "precision", "recall", "f1", "roc_auc", "far"]]
        .agg(["mean", "std"])
        .round(4)
    )
    lodo_ozet.columns = [f"{a}_{b}" for a, b in lodo_ozet.columns]
    lodo_ozet = lodo_ozet.reset_index()
    lodo_ozet.to_csv(os.path.join(OZET_KLASOR, "lodo_ortalama.csv"), index=False)
    print("=== LODO ORTALAMA ÖZETİ ===")
    print(lodo_ozet[["model_adi", "accuracy_mean", "f1_mean", "roc_auc_mean", "far_mean"]].to_string(index=False))
    return df, lodo_ozet


def grafik_birlesik_karsilastirma(df):
    b = df[df["duzen"] == "birlesik"].copy()
    x = np.arange(len(b))
    w = 0.2
    plt.figure(figsize=(11, 5.2))
    plt.bar(x - 1.5 * w, b["accuracy"] * 100, w, label="Accuracy (%)", color="#4C78A8")
    plt.bar(x - 0.5 * w, b["f1"] * 100, w, label="F1-Score (%)", color="#72B7B2")
    plt.bar(x + 0.5 * w, b["roc_auc"] * 100, w, label="ROC-AUC (%)", color="#54A24B")
    plt.bar(x + 1.5 * w, b["far"] * 100, w, label="FAR / Yanlış Alarm (%)", color="#E45756")
    plt.xticks(x, b["model_adi"], fontsize=10)
    plt.ylabel("Yüzde (%)")
    plt.ylim(0, 112)
    plt.title("Birleşik Test Kümesi — 5 Modelin Performans ve Yanlış Alarm (FAR) Karşılaştırması", fontsize=11)
    plt.legend(ncol=4, loc="upper center", frameon=False)
    plt.grid(axis="y", alpha=0.3)
    for i, row in enumerate(b.itertuples()):
        plt.text(i - 1.5 * w, row.accuracy * 100 + 1.2, f"{row.accuracy*100:.1f}", ha="center", fontsize=7.5)
        plt.text(i + 1.5 * w, row.far * 100 + 1.2, f"{row.far*100:.1f}", ha="center", fontsize=7.5, color="#B22222", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OZET_KLASOR, "grafik1_birlesik_karsilastirma.png"), dpi=160)
    plt.close()


def grafik_lodo_genelleme(df):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(MODELLER))
    w = 0.19
    renkler = {"birlesik": "#2E86AB", "lodo_vs1": "#F6AE2D", "lodo_vs2": "#F26419", "lodo_vs3": "#86BBD8"}

    for ax, metrik, baslik, ylabel in [
        (axes[0], "roc_auc", "Veri Setleri Arası Genelleme — ROC-AUC", "ROC-AUC"),
        (axes[1], "far", "Veri Setleri Arası Yanlış Alarm Oranı (FAR)", "FAR (Düşük = Daha İyi)"),
    ]:
        for k, d in enumerate(DUZENLER):
            sub = df[df["duzen"] == d].set_index("model").loc[MODELLER]
            ax.bar(x + (k - 1.5) * w, sub[metrik].values, w, label=DUZEN_ETIKET[d], color=renkler[d])
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_ETIKET[m] for m in MODELLER], rotation=15, fontsize=9)
        ax.set_title(baslik, fontsize=11)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)

    axes[0].set_ylim(0, 1.08)
    axes[1].set_ylim(0, 0.45)
    plt.tight_layout()
    plt.savefig(os.path.join(OZET_KLASOR, "grafik2_lodo_genelleme.png"), dpi=160)
    plt.close()


def grafik_birlesik_roc(df):
    plt.figure(figsize=(6.8, 5.5))
    for m in MODELLER:
        csv_yolu = os.path.join(FAZ2_KOK, "birlesik", m, "test_tahminleri.csv")
        if not os.path.exists(csv_yolu):
            continue
        tdf = pd.read_csv(csv_yolu)
        fpr, tpr, _ = roc_curve(tdf["etiket"], tdf["olasilik_iha"])
        auc = roc_auc_score(tdf["etiket"], tdf["olasilik_iha"])
        plt.plot(fpr, tpr, lw=2, label=f"{MODEL_ETIKET[m]} (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    plt.xlabel("Yanlış Alarm Oranı (FAR / FPR)")
    plt.ylabel("Duyarlılık (Recall / TPR)")
    plt.title("Birleşik Test Kümesi — Tüm Modellerin ROC Eğrileri")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OZET_KLASOR, "grafik3_birlesik_roc_egrileri.png"), dpi=160)
    plt.close()


def hata_analizi_yap():
    """
    Araştırma Sorusu 3: Yanlış alarmlar (kuş -> İHA, FP) hangi görsel koşullarda yoğunlaşıyor?
    En iyi genelleme yapan model (MobileNetV3) üzerinde LODO (VS2 ve VS3) ve Birleşik tahminlerini
    nesne boyutu (kisa_kenar_px) ve arka plan parlaklığına göre analiz eder.
    """
    ozet_hata = {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # 1) Nesne boyutuna göre FAR ve FN (LODO VS2 + LODO VS3 birleştirilmiş, kutu etiketli örnekler)
    lodo_kutu_parcalari = []
    for d in ["lodo_vs2", "lodo_vs3"]:
        p = os.path.join(FAZ2_KOK, d, "mobilenet_v3", "test_tahminleri.csv")
        tdf = pd.read_csv(p)
        tdf["duzen"] = d
        lodo_kutu_parcalari.append(tdf)
    kdf = pd.concat(lodo_kutu_parcalari, ignore_index=True)
    kdf = kdf[kdf["etiket_turu"] == "kutu"].copy()
    kdf["kisa_kenar_px"] = pd.to_numeric(kdf["kisa_kenar_px"], errors="coerce")

    araliklar = [0, 16, 32, 64, 1000]
    etiketler = ["8–16 px\n(Çok küçük)", "16–32 px\n(Küçük)", "32–64 px\n(Orta)", "64+ px\n(Büyük)"]
    kdf["boyut_grubu"] = pd.cut(kdf["kisa_kenar_px"], bins=araliklar, labels=etiketler)

    far_list, fnr_list, n_kus_list, n_iha_list = [], [], [], []
    boyut_rapor = {}
    for g in etiketler:
        sub = kdf[kdf["boyut_grubu"] == g]
        kus = sub[sub["etiket"] == 0]
        iha = sub[sub["etiket"] == 1]
        far = float((kus["tahmin"] == 1).mean()) if len(kus) > 0 else 0.0
        fnr = float((iha["tahmin"] == 0).mean()) if len(iha) > 0 else 0.0
        far_list.append(far * 100)
        fnr_list.append(fnr * 100)
        n_kus_list.append(len(kus))
        n_iha_list.append(len(iha))
        boyut_rapor[g.replace("\n", " ")] = {
            "n_kus": int(len(kus)),
            "n_iha": int(len(iha)),
            "far_pct": round(far * 100, 2),
            "fnr_pct": round(fnr * 100, 2),
        }
    ozet_hata["lodo_mobilenet_boyut_analizi"] = boyut_rapor

    x = np.arange(len(etiketler))
    w = 0.35
    axes[0].bar(x - w / 2, far_list, w, label="Yanlış Alarm / FAR (Kuş → İHA)", color="#E45756")
    axes[0].bar(x + w / 2, fnr_list, w, label="Kaçırılan İHA / FNR (İHA → Kuş)", color="#4C78A8")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(etiketler, fontsize=9)
    axes[0].set_ylabel("Hata Oranı (%)")
    axes[0].set_title("Nesne Boyutuna Göre LODO Hata Oranları (MobileNetV3)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)
    for i in range(len(x)):
        axes[0].text(i - w / 2, far_list[i] + 1.5, f"%{far_list[i]:.1f}", ha="center", fontsize=8)
        axes[0].text(i + w / 2, fnr_list[i] + 1.5, f"%{fnr_list[i]:.1f}", ha="center", fontsize=8)

    # 2) Yanlış alarm (FP) vs Doğru elenen kuş (TN) görsel özellikleri (parlaklık ve kontrast)
    kus_df = kdf[kdf["etiket"] == 0].copy()
    fp_df = kus_df[kus_df["tahmin"] == 1]
    tn_df = kus_df[kus_df["tahmin"] == 0]

    def gorsel_ozellik_olcum(sub_df, max_n=400):
        ornek = sub_df.sample(min(max_n, len(sub_df)), random_state=42)
        parlaklik, kontrast, beyaz_oran, kenar_yogun = [], [], [], []
        for yol in ornek["dosya"]:
            tam = dosya_yolunu_coz(yol)
            buf = np.fromfile(tam, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None:
                continue
            gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            parlaklik.append(float(gri.mean()) / 255.0)
            kontrast.append(float(gri.std()) / 255.0)
            beyaz_oran.append(float((img.min(axis=2) > 235).mean()))
            lap = cv2.Laplacian(gri, cv2.CV_64F).var()
            kenar_yogun.append(float(lap))
        return {
            "n": len(parlaklik),
            "ort_parlaklik": round(float(np.mean(parlaklik)), 4),
            "ort_kontrast": round(float(np.mean(kontrast)), 4),
            "ort_beyaz_oran": round(float(np.mean(beyaz_oran)), 4),
            "medyan_netlik_laplacian": round(float(np.median(kenar_yogun)), 2),
        }

    fp_oz = gorsel_ozellik_olcum(fp_df)
    tn_oz = gorsel_ozellik_olcum(tn_df)
    ozet_hata["lodo_mobilenet_fp_vs_tn_gorsel_kosullar"] = {"FP_yanlis_alarm": fp_oz, "TN_dogru_kus": tn_oz}

    metrik_adlari = ["Ortalama\nParlaklık", "Ortalama\nKontrast", "Beyaz Piksel\nOranı"]
    fp_vals = [fp_oz["ort_parlaklik"] * 100, fp_oz["ort_kontrast"] * 100, fp_oz["ort_beyaz_oran"] * 100]
    tn_vals = [tn_oz["ort_parlaklik"] * 100, tn_oz["ort_kontrast"] * 100, tn_oz["ort_beyaz_oran"] * 100]
    x2 = np.arange(len(metrik_adlari))
    axes[1].bar(x2 - w / 2, fp_vals, w, label=f"Yanlış Alarm — FP (n={len(fp_df)})", color="#E45756")
    axes[1].bar(x2 + w / 2, tn_vals, w, label=f"Doğru Kuş — TN (n={len(tn_df)})", color="#54A24B")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(metrik_adlari, fontsize=9)
    axes[1].set_ylabel("Oran / Yüzde (%)")
    axes[1].set_title("Yanlış Alarmlarda Görsel Koşullar (FP vs. TN)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)
    for i in range(len(x2)):
        axes[1].text(i - w / 2, fp_vals[i] + 1.2, f"%{fp_vals[i]:.1f}", ha="center", fontsize=8)
        axes[1].text(i + w / 2, tn_vals[i] + 1.2, f"%{tn_vals[i]:.1f}", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OZET_KLASOR, "grafik4_hata_analizi_boyut_parlaklik.png"), dpi=160)
    plt.close()

    with open(os.path.join(OZET_KLASOR, "hata_analizi_ozeti.json"), "w", encoding="utf-8") as f:
        json.dump(ozet_hata, f, ensure_ascii=False, indent=2)
    print("\n=== HATA ANALİZİ ÖZETİ ===")
    print(json.dumps(ozet_hata, ensure_ascii=False, indent=2))
    return ozet_hata


class GradCAM:
    """Son evrişim katmanı üzerinde standart Grad-CAM hesaplayıcısı."""

    def __init__(self, model, hedef_katman):
        self.model = model
        self.aktivasyon = None
        self.gradyan = None
        self._h1 = hedef_katman.register_forward_hook(self._ileri_hook)
        self._h2 = hedef_katman.register_full_backward_hook(self._geri_hook)

    def _ileri_hook(self, module, inp, out):
        self.aktivasyon = out.detach()

    def _geri_hook(self, module, grad_in, grad_out):
        self.gradyan = grad_out[0].detach()

    def uret(self, x_tensor, hedef_sinif=1):
        self.model.zero_grad()
        cikis = self.model(x_tensor)
        skor = cikis[:, hedef_sinif].sum()
        skor.backward()
        agirlik = self.gradyan.mean(dim=(2, 3), keepdim=True)
        cam = (agirlik * self.aktivasyon).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        prob_iha = float(torch.softmax(cikis.detach(), dim=1)[0, 1].item())
        return cam, prob_iha

    def kapat(self):
        self._h1.remove()
        self._h2.remove()


def gradcam_bindirme(pil_img, cam, alpha=0.45):
    img_np = np.array(pil_img.resize((224, 224)).convert("RGB"))
    isi = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    isi = cv2.cvtColor(isi, cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * img_np + alpha * isi)


def gradcam_gorselleri_uret():
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_ORT, std=IMAGENET_STD),
    ])

    # 1) Birleşik MobileNetV3: TP, TN, FP (Yanlış Alarm), FN (Kaçırılan İHA) örnekleri
    model_b = model_olustur("mobilenet_v3", sinif_sayisi=2, on_egitimli=False).to(cihaz)
    model_b.load_state_dict(torch.load(os.path.join(PROJE_KOKU, "models", "birlesik", "mobilenet_v3_best.pt"), map_location=cihaz, weights_only=True))
    model_b.eval()
    gcam_b = GradCAM(model_b, model_b.features[-1])

    tdf_b = pd.read_csv(os.path.join(FAZ2_KOK, "birlesik", "mobilenet_v3", "test_tahminleri.csv"))
    kategoriler = [
        ("Doğru İHA (TP)", tdf_b[(tdf_b["etiket"] == 1) & (tdf_b["tahmin"] == 1)].sort_values("olasilik_iha", ascending=False).head(4)),
        ("Doğru Kuş (TN)", tdf_b[(tdf_b["etiket"] == 0) & (tdf_b["tahmin"] == 0)].sort_values("olasilik_iha", ascending=True).head(4)),
        ("Yanlış Alarm (FP: Kuş → İHA)", tdf_b[(tdf_b["etiket"] == 0) & (tdf_b["tahmin"] == 1)].sort_values("olasilik_iha", ascending=False).head(4)),
        ("Kaçırılan İHA (FN: İHA → Kuş)", tdf_b[(tdf_b["etiket"] == 1) & (tdf_b["tahmin"] == 0)].sort_values("olasilik_iha", ascending=True).head(4)),
    ]

    fig, axes = plt.subplots(4, 4, figsize=(13, 12.5))
    for r, (kat_adi, sub) in enumerate(kategoriler):
        for c in range(4):
            ax = axes[r, c]
            if c >= len(sub):
                ax.axis("off")
                continue
            row = sub.iloc[c]
            pil_img = Image.open(dosya_yolunu_coz(row["dosya"])).convert("RGB")
            x_t = eval_tf(pil_img).unsqueeze(0).to(cihaz)
            cam, prob = gcam_b.uret(x_t, hedef_sinif=1)
            bindirme = gradcam_bindirme(pil_img, cam)
            ax.imshow(bindirme)
            ax.set_title(f"{kat_adi}\n{row['veri_seti']} | P(İHA)={prob:.2f}", fontsize=8.5)
            ax.axis("off")
    plt.suptitle("Birleşik Test Kümesi — MobileNetV3 Grad-CAM Açıklanabilirlik ve Hata Analizi", fontsize=12, y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(OZET_KLASOR, "grafik5_gradcam_birlesik_ornekler.png"), dpi=150)
    plt.close()
    gcam_b.kapat()

    # 2) LODO (VS2 ve VS3 hariç) Yanlış Alarm (FP) Grad-CAM karşılaştırması: Orijinal vs Grad-CAM
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8))
    for r, d in enumerate(["lodo_vs2", "lodo_vs3"]):
        m_lodo = model_olustur("mobilenet_v3", sinif_sayisi=2, on_egitimli=False).to(cihaz)
        m_lodo.load_state_dict(torch.load(os.path.join(PROJE_KOKU, "models", d, "mobilenet_v3_best.pt"), map_location=cihaz, weights_only=True))
        m_lodo.eval()
        gcam = GradCAM(m_lodo, m_lodo.features[-1])

        tdf = pd.read_csv(os.path.join(FAZ2_KOK, d, "mobilenet_v3", "test_tahminleri.csv"))
        fp_top = tdf[(tdf["etiket"] == 0) & (tdf["tahmin"] == 1)].sort_values("olasilik_iha", ascending=False).head(4)
        for c in range(4):
            ax = axes[r, c]
            row = fp_top.iloc[c]
            pil_img = Image.open(dosya_yolunu_coz(row["dosya"])).convert("RGB")
            x_t = eval_tf(pil_img).unsqueeze(0).to(cihaz)
            cam, prob = gcam.uret(x_t, hedef_sinif=1)
            ax.imshow(gradcam_bindirme(pil_img, cam))
            kpx = row["kisa_kenar_px"]
            kpx_str = f"{float(kpx):.0f}px" if pd.notna(kpx) else "tam"
            ax.set_title(f"{DUZEN_ETIKET[d]} — FP (Kuş→İHA)\nP(İHA)={prob:.2f} | kenar={kpx_str}", fontsize=8.5)
            ax.axis("off")
        gcam.kapat()

    plt.suptitle("LODO Genelleme Testi — En Yüksek Güvenli Yanlış Alarmlar (Grad-CAM, MobileNetV3)", fontsize=12, y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(OZET_KLASOR, "grafik6_gradcam_lodo_yanlis_alarmlar.png"), dpi=150)
    plt.close()
    print("Grad-CAM görselleri kaydedildi.")


if __name__ == "__main__":
    df, _ = tum_sonuclari_topla()
    grafik_birlesik_karsilastirma(df)
    grafik_lodo_genelleme(df)
    grafik_birlesik_roc(df)
    hata_analizi_yap()
    gradcam_gorselleri_uret()
    print("\nTÜM ÖZET TABLO VE GRAFİKLER HAZIR:", OZET_KLASOR)

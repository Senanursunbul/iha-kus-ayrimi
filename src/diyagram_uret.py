"""
Kılavuz Madde 1 ve 2 için yüksek çözünürlüklü Pipeline Akış Diyagramı ve
5 Modelin Blok Mimari Diyagramını üretir.
Çıktılar: rapor_ciktilari/faz2/ozet/diyagram1_pipeline.png ve diyagram2_mimariler.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from veri_yukleyici import PROJE_KOKU

OZET_KLASOR = os.path.join(PROJE_KOKU, "rapor_ciktilari", "faz2", "ozet")
os.makedirs(OZET_KLASOR, exist_ok=True)


def kutu_ciz(ax, x, y, w, h, baslik, alt_metin, renk="#DCEEFB", kenar="#2B6CB0", baslik_size=9.5, alt_size=8):
    kutu = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=renk, edgecolor=kenar, linewidth=1.6,
    )
    ax.add_patch(kutu)
    ax.text(x + w / 2, y + h * 0.68, baslik, ha="center", va="center", fontsize=baslik_size, fontweight="bold", color="#1A202C")
    if alt_metin:
        ax.text(x + w / 2, y + h * 0.28, alt_metin, ha="center", va="center", fontsize=alt_size, color="#2D3748")


def ok_ciz(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#4A5568", lw=1.8, mutation_scale=14))


def pipeline_diyagrami_uret():
    fig, ax = plt.subplots(figsize=(14, 5.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    ax.text(7.0, 5.28, "Genel Proje İş Akışı (Pipeline) ve Veri Sızıntısı Önleme Süreci",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#1A202C")

    # Üst satır: Veri -> Temizleme -> Kırpma -> Bölme
    kutu_ciz(ax, 0.3, 3.1, 2.9, 1.55, "1. Ham Veri Setleri",
             "VS1 (4.104) + VS2 (17.936)\n+ VS3 (6.029) = 28.069 görsel\n3 bağımsız açık kaynak",
             renk="#EBF8FF", kenar="#3182CE")
    ok_ciz(ax, 3.25, 3.87, 3.65, 3.87)

    kutu_ciz(ax, 3.7, 3.1, 3.1, 1.55, "2. Kalite & Sızıntı Temizliği",
             "VS3 .rf. kopya eleme (3.501)\nArtırma/uçak izi + MD5\n64-bit pHash (Hamming ≤ 4)\n→ 20.421 temiz kaynak",
             renk="#FFF5F5", kenar="#C53030")
    ok_ciz(ax, 6.85, 3.87, 7.25, 3.87)

    kutu_ciz(ax, 7.3, 3.1, 3.0, 1.55, "3. Odaklı Kırpma & Ön İşleme",
             "Çokgen→Kutu dönüşümü\n%20 paylı kırpma, min_kenar=8px\nmax_alan=0.60, 224×224 RGB\n→ 26.533 hedef örneği",
             renk="#F0FFF4", kenar="#2F855A")
    ok_ciz(ax, 10.35, 3.87, 10.75, 3.87)

    kutu_ciz(ax, 10.8, 3.1, 2.9, 1.55, "4. Stratifiye Grup Bölme",
             "Ortak video + grup bazlı\n%80 Train / %10 Valid / %10 Test\n+ 3 Katlı LODO düzeni\nSızıntı kontrolü = 0",
             renk="#FAF5FF", kenar="#6B46C1")

    # Aşağı yönlü ok
    ok_ciz(ax, 12.25, 3.05, 12.25, 2.35)

    # Alt satır (sağdan sola): Artırma/Norm -> Eğitim -> Test & Metrik -> Grad-CAM & İyileştirme
    kutu_ciz(ax, 10.3, 0.65, 3.4, 1.65, "5. Normalizasyon & Veri Artırma",
             "ImageNet Norm (tüm bölümler)\nYalnızca Train: Flip, Rot(15°), ColorJitter\nDG Deneyi: +Blur, ResizedCrop,\nGrayscale, Erasing, LabelSmooth",
             renk="#FFFAF0", kenar="#C05621")
    ok_ciz(ax, 10.25, 1.48, 9.75, 1.48)

    kutu_ciz(ax, 6.4, 0.65, 3.3, 1.65, "6. Model Eğitimi (5 Mimari)",
             "HOG+SVM | Sıfırdan CNN\nMobileNetV3 | EfficientNet-B0 | ResNet-50\nSınıf ağırlıklı CrossEntropy, AdamW,\nAMP FP16, CosineLR, Early Stopping",
             renk="#EBF8FF", kenar="#2B6CB0")
    ok_ciz(ax, 6.35, 1.48, 5.85, 1.48)

    kutu_ciz(ax, 3.2, 0.65, 2.6, 1.65, "7. Değerlendirme",
             "Accuracy, Precision, Recall,\nF1-Score, ROC-AUC, FAR\nBirleşik + 3 Katlı LODO\n(Toplam 23 deney)",
             renk="#F0FFF4", kenar="#276749")
    ok_ciz(ax, 3.15, 1.48, 2.75, 1.48)

    kutu_ciz(ax, 0.3, 0.65, 2.4, 1.65, "8. Hata & Grad-CAM",
             "Yanlış alarm (FP) analizi\nBoyut & netlik (Laplacian)\nGrad-CAM ısı haritaları\nLiteratür kıyaslaması",
             renk="#FFF5F7", kenar="#B83280")

    plt.tight_layout()
    plt.savefig(os.path.join(OZET_KLASOR, "diyagram1_pipeline.png"), dpi=200)
    plt.close()


def mimari_diyagrami_uret():
    fig, ax = plt.subplots(figsize=(14, 7.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    ax.text(7.0, 7.3, "Projede Karşılaştırılan 5 Model / Mimarinin Blok Diyagramları (Giriş → Özellik Çıkarımı → İkili Çıkış)",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1A202C")

    satirlar = [
        ("HOG + SVM\n(Klasik / Uygun Olmayan)", "#EDF2F7", "#4A5568", [
            ("Giriş", "128×128×1\nGri Tonlama"),
            ("HOG Çıkarıcı", "9 yönelim, 16×16 hücre\n2×2 blok, L2-Hys\n→ 1.764 öznitelik"),
            ("Ölçekleme", "StandardScaler\n(Train fit)"),
            ("Sınıflandırıcı", "LinearSVC (C=0.01)\nclass_weight=balanced\n+ Sigmoid Kalibrasyon"),
            ("Çıkış", "P(İHA) ∈ [0,1]\n2 Sınıf"),
        ]),
        ("Sıfırdan CNN\n(Ön Eğitimsiz, 0.39M)", "#FFF5F5", "#C53030", [
            ("Giriş", "224×224×3\nRGB Norm."),
            ("Blok 1–2", "Conv(3×3,32)→BN→ReLU→Pool\nConv(3×3,64)→BN→ReLU→Pool\n224→56"),
            ("Blok 3–4", "Conv(3×3,128)→BN→ReLU→Pool\nConv(3×3,256)→BN→ReLU→Pool\n56→14"),
            ("Başlık (Head)", "AdaptiveAvgPool(1×1)\nDropout(0.3)\nLinear(256→2)"),
            ("Çıkış", "Softmax → 2\n(Kuş / İHA)"),
        ]),
        ("MobileNetV3-Large\n(ImageNet, 5.4M — En Dengeli)", "#F0FFF4", "#2F855A", [
            ("Giriş", "224×224×3\nRGB Norm."),
            ("Stem + bneck 1–6", "Conv 3×3 (h-swish)\nDepthwise Separable\nInverted Residuals"),
            ("bneck 7–15 + SE", "Squeeze-and-Excitation\nh-swish / ReLU\n5×5 & 3×3 DWConv"),
            ("Başlık (Head)", "Conv 1×1 (960) → GAP\nLinear(960→1280, h-swish)\nDropout → Linear(1280→2)"),
            ("Çıkış", "Softmax → 2\n(Kuş / İHA)"),
        ]),
        ("EfficientNet-B0\n(ImageNet, 5.3M)", "#EBF8FF", "#2B6CB0", [
            ("Giriş", "224×224×3\nRGB Norm."),
            ("Stem + MBConv1", "Conv 3×3 (SiLU)\nMBConv1 (3×3)\nCompound Scaling"),
            ("MBConv6 Blokları", "15× MBConv6 (3×3 & 5×5)\nSqueeze-and-Excitation\nSiLU aktivasyon"),
            ("Başlık (Head)", "Conv 1×1 (1280) → GAP\nDropout(0.2)\nLinear(1280→2)"),
            ("Çıkış", "Softmax → 2\n(Kuş / İHA)"),
        ]),
        ("ResNet-50\n(ImageNet, 25.6M)", "#FAF5FF", "#6B46C1", [
            ("Giriş", "224×224×3\nRGB Norm."),
            ("Stem", "Conv 7×7 (64, s=2)\nBN → ReLU\nMaxPool 3×3"),
            ("4 Artık Aşama", "Bottleneck (1×1, 3×3, 1×1)\n[3, 4, 6, 3] blok\nAtlama (Skip) Bağlantıları"),
            ("Başlık (Head)", "AdaptiveAvgPool(1×1)\n2048 öznitelik\nLinear(2048→2)"),
            ("Çıkış", "Softmax → 2\n(Kuş / İHA)"),
        ]),
    ]

    x_konumlar = [2.65, 4.45, 7.15, 9.85, 12.25]
    genislikler = [1.55, 2.45, 2.45, 2.15, 1.50]

    for idx, (model_etiket, renk, kenar, bloklar) in enumerate(satirlar):
        y = 5.8 - idx * 1.38
        # Sol model adı kutusu
        kutu_ciz(ax, 0.2, y, 2.25, 1.12, model_etiket, "", renk=renk, kenar=kenar, baslik_size=8.8)
        for j, (b_baslik, b_alt) in enumerate(bloklar):
            bx = x_konumlar[j]
            bw = genislikler[j]
            kutu_ciz(ax, bx, y, bw, 1.12, b_baslik, b_alt, renk=renk, kenar=kenar, baslik_size=8.5, alt_size=7.3)
            if j > 0:
                prev_x = x_konumlar[j - 1] + genislikler[j - 1]
                ok_ciz(ax, prev_x + 0.03, y + 0.56, bx - 0.03, y + 0.56)

    plt.tight_layout()
    plt.savefig(os.path.join(OZET_KLASOR, "diyagram2_mimariler.png"), dpi=200)
    plt.close()


if __name__ == "__main__":
    pipeline_diyagrami_uret()
    mimari_diyagrami_uret()
    print("Diyagramlar kaydedildi:", OZET_KLASOR)

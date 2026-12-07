"""
Değerlendirme metrikleri ve görselleştirme yardımcıları.
Pozitif sınıf: İHA (drone = 1), Negatif sınıf: Kuş (bird = 0).
Yanlış Alarm Oranı (FAR) = FP / (FP + TN) -> gerçek kuşların İHA sanılma oranı.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)


def metrikleri_hesapla(y_gercek, y_olasilik, esik=0.5):
    """İkili sınıflandırma metriklerini ve Yanlış Alarm Oranını (FAR) hesaplar."""
    y_gercek = np.asarray(y_gercek, dtype=int)
    y_olasilik = np.asarray(y_olasilik, dtype=float)
    y_tahmin = (y_olasilik >= esik).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_gercek, y_tahmin, labels=[0, 1]).ravel()
    far = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    try:
        auc = float(roc_auc_score(y_gercek, y_olasilik))
    except ValueError:
        auc = float("nan")

    return {
        "esik": float(esik),
        "n_ornek": int(len(y_gercek)),
        "accuracy": float(accuracy_score(y_gercek, y_tahmin)),
        "precision": float(precision_score(y_gercek, y_tahmin, zero_division=0)),
        "recall": float(recall_score(y_gercek, y_tahmin, zero_division=0)),
        "f1": float(f1_score(y_gercek, y_tahmin, zero_division=0)),
        "roc_auc": auc,
        "far": far,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def karisiklik_matrisi_ciz(sonuc, baslik, kayit_yolu):
    """2x2 karışıklık matrisini (Kuş=0, İHA=1) PNG olarak kaydeder."""
    mat = np.array([[sonuc["tn"], sonuc["fp"]], [sonuc["fn"], sonuc["tp"]]])
    os.makedirs(os.path.dirname(kayit_yolu), exist_ok=True)
    plt.figure(figsize=(5, 4.2))
    plt.imshow(mat, cmap="Blues")
    plt.title(baslik, fontsize=10)
    plt.colorbar()
    etiketler = ["Kuş (0)", "İHA (1)"]
    plt.xticks([0, 1], etiketler)
    plt.yticks([0, 1], etiketler)
    plt.xlabel("Tahmin")
    plt.ylabel("Gerçek")
    esik = mat.max() / 2.0
    for i in range(2):
        for j in range(2):
            renk = "white" if mat[i, j] > esik else "black"
            plt.text(j, i, str(mat[i, j]), ha="center", va="center", color=renk, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(kayit_yolu, dpi=150)
    plt.close()


def roc_egri_ciz(y_gercek, y_olasilik, baslik, kayit_yolu):
    """ROC eğrisini PNG olarak kaydeder."""
    fpr, tpr, _ = roc_curve(y_gercek, y_olasilik)
    auc = roc_auc_score(y_gercek, y_olasilik)
    os.makedirs(os.path.dirname(kayit_yolu), exist_ok=True)
    plt.figure(figsize=(5.5, 4.5))
    plt.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("Yanlış Alarm Oranı (FAR / FPR)")
    plt.ylabel("Duyarlılık (Recall / TPR)")
    plt.title(baslik, fontsize=10)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(kayit_yolu, dpi=150)
    plt.close()


def sonuc_kaydet(sonuc_sozlugu, json_yolu):
    """Deney sonuçlarını düzenli JSON olarak kaydeder."""
    os.makedirs(os.path.dirname(json_yolu), exist_ok=True)
    with open(json_yolu, "w", encoding="utf-8") as f:
        json.dump(sonuc_sozlugu, f, ensure_ascii=False, indent=2)

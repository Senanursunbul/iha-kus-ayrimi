"""
Klasik temel çizgi (baseline) / veri setine uygun olmayan mimari referansı: HOG + SVM.
El yapımı yerel gradyan histogramları (HOG) ve sınıf ağırlıklı doğrusal SVM (LinearSVC + CalibratedClassifierCV)
kullanarak derin öğrenme öncesi alt sınırı ölçer.
"""
import argparse
import os
import time
import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from tqdm import tqdm

from veri_yukleyici import PROJE_KOKU, deney_tablosu_getir
from metrikler import metrikleri_hesapla, karisiklik_matrisi_ciz, roc_egri_ciz, sonuc_kaydet


def hog_ozellikleri_cikar(df, boyut=128, orientasyon=9, hucre=(16, 16), blok=(2, 2)):
    """DataFrame'deki görsellerden gri tonlamalı HOG öznitelik matrisini çıkarır."""
    ozellikler = []
    for yol in tqdm(df["tam_yol"].tolist(), desc="HOG çıkarılıyor", leave=False):
        buf = np.fromfile(yol, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (boyut, boyut), interpolation=cv2.INTER_AREA)
        feat = hog(
            img,
            orientations=orientasyon,
            pixels_per_cell=hucre,
            cells_per_block=blok,
            block_norm="L2-Hys",
            feature_vector=True,
        )
        ozellikler.append(feat)
    return np.asarray(ozellikler, dtype=np.float32)


def calistir(duzen="birlesik", c_listesi=(0.01, 0.1, 1.0), seed=42):
    t0 = time.time()
    train_df, valid_df, test_df = deney_tablosu_getir(duzen=duzen, seed=seed)
    print(f"[HOG+SVM | {duzen}] train={len(train_df)}, valid={len(valid_df)}, test={len(test_df)}")

    X_train = hog_ozellikleri_cikar(train_df)
    y_train = train_df["etiket"].values
    X_valid = hog_ozellikleri_cikar(valid_df)
    y_valid = valid_df["etiket"].values
    X_test = hog_ozellikleri_cikar(test_df)
    y_test = test_df["etiket"].values

    print(f"HOG öznitelik boyutu: {X_train.shape[1]}")

    # Doğrulama kümesinde en iyi C parametresini seç (sınıf ağırlıklı: balanced)
    en_iyi_f1 = -1.0
    en_iyi_c = None
    en_iyi_model = None
    en_iyi_valid_sonuc = None

    for c_val in c_listesi:
        base_svm = LinearSVC(C=c_val, class_weight="balanced", random_state=seed, max_iter=5000)
        clf = make_pipeline(StandardScaler(), CalibratedClassifierCV(base_svm, cv=3, method="sigmoid"))
        clf.fit(X_train, y_train)
        v_prob = clf.predict_proba(X_valid)[:, 1]
        v_res = metrikleri_hesapla(y_valid, v_prob)
        print(f"  C={c_val:<5} -> Valid F1={v_res['f1']:.4f} | AUC={v_res['roc_auc']:.4f} | FAR={v_res['far']:.4f}")
        if v_res["f1"] > en_iyi_f1:
            en_iyi_f1 = v_res["f1"]
            en_iyi_c = c_val
            en_iyi_model = clf
            en_iyi_valid_sonuc = v_res

    # Test değerlendirmesi
    test_prob = en_iyi_model.predict_proba(X_test)[:, 1]
    test_sonuc = metrikleri_hesapla(y_test, test_prob)
    sure_sn = round(time.time() - t0, 1)

    print(
        f"[TEST | HOG+SVM | {duzen} | C={en_iyi_c}] "
        f"Acc={test_sonuc['accuracy']:.4f} | Prec={test_sonuc['precision']:.4f} | "
        f"Rec={test_sonuc['recall']:.4f} | F1={test_sonuc['f1']:.4f} | "
        f"AUC={test_sonuc['roc_auc']:.4f} | FAR={test_sonuc['far']:.4f} ({sure_sn}s)"
    )

    # Sonuçları ve tahminleri kaydet
    cikti_klasor = os.path.join(PROJE_KOKU, "rapor_ciktilari", "faz2", duzen, "hog_svm")
    os.makedirs(cikti_klasor, exist_ok=True)

    ozet = {
        "model": "hog_svm",
        "duzen": duzen,
        "en_iyi_C": en_iyi_c,
        "hog_boyut": int(X_train.shape[1]),
        "sure_sn": sure_sn,
        "valid": en_iyi_valid_sonuc,
        "test": test_sonuc,
    }
    sonuc_kaydet(ozet, os.path.join(cikti_klasor, "sonuc.json"))

    tahmin_df = test_df[["dosya", "veri_seti", "sinif", "etiket_turu", "alan_orani", "kisa_kenar_px", "etiket"]].copy()
    tahmin_df["olasilik_iha"] = test_prob
    tahmin_df["tahmin"] = (test_prob >= 0.5).astype(int)
    tahmin_df.to_csv(os.path.join(cikti_klasor, "test_tahminleri.csv"), index=False)

    karisiklik_matrisi_ciz(
        test_sonuc,
        f"HOG+SVM ({duzen}) - Karışıklık Matrisi",
        os.path.join(cikti_klasor, "karisiklik_matrisi.png"),
    )
    roc_egri_ciz(
        y_test,
        test_prob,
        f"HOG+SVM ({duzen}) - ROC Eğrisi",
        os.path.join(cikti_klasor, "roc_egrisi.png"),
    )
    return ozet


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HOG + SVM temel çizgi eğitimi")
    parser.add_argument("--duzen", default="birlesik", choices=["birlesik", "lodo_vs1", "lodo_vs2", "lodo_vs3"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    calistir(duzen=args.duzen, seed=args.seed)

# Hava Savunma Gözetimi İçin Derin Öğrenme ile İHA–Kuş Ayrımı
**Yanlış Alarm (FAR) ve Veri Setleri Arası Genelleme (LODO) Analizi**

**Öğrenci:** Sena Nur Sünbül (241230031)  
**Ders:** Uygulamalı Yapay Zeka — Dönem Projesi  

---

## Proje Özeti

Küçük insansız hava araçlarının (İHA) görüntü tabanlı tespitinde en kritik sorunlardan biri, özellikle uzak mesafedeki kuşların İHA sanılarak yanlış alarm (false positive) üretmesidir. Bu projede üç bağımsız açık veri seti (toplam 28.069 ham görüntü; temizleme ve hedef kırpma sonrası sızıntısız 26.533 hedef örneği) üzerinde **5 farklı model/mimari** (klasik/uygun olmayan temel çizgi dâhil) hem **birleşik test kümesinde** hem de **Bir Veri Setini Dışarıda Bırak (Leave-One-Dataset-Out — LODO)** düzeninde değerlendirilmiştir.

### Araştırma Soruları
1. İHA–kuş ayrımında doğruluk, yanlış alarm ve verimlilik açısından en dengeli sonucu hangi mimari vermektedir?
2. Bir veri setinde eğitilen modeller hiç görmedikleri başka bir veri setine nasıl genellenmektedir?
3. Yanlış alarmlar (kuşun İHA sanıldığı durumlar) hangi görsel koşullarda yoğunlaşmaktadır?

---

## Kullanılan Veri Setleri

| Kod | Veri Seti | Kaynak | Ham Görüntü | Temiz Parça |
| :---: | :--- | :--- | :---: | :---: |
| **VS1** | Drone vs Bird: Aerial Object Classification | [Kaggle (muhammadsaoodsarwar)](https://www.kaggle.com/datasets/muhammadsaoodsarwar/drone-vs-bird) | 4.104 | 1.689 |
| **VS2** | Drone-vs-Bird (YOLO) | [Kaggle (romsham)](https://www.kaggle.com/datasets/romsham/dronevsbird-foryolo) | 17.936 | 17.017 |
| **VS3** | Drone vs bird v3 (sürüm 3) | [Roboflow Universe (CC BY 4.0)](https://universe.roboflow.com/drone-vs-bird-4idpt/drone-vs-bird-v3/dataset/3) | 6.029 | 7.827 |

*Ön işleme:* Roboflow `.rf.` artırılmış kopya temizliği, uçak/artırma izi eleme, MD5 + 64-bit DCT pHash (Hamming ≤ 4) ile veri seti içi ve veri setleri arası yakın kopya temizliği, %20 paylı hedef kırpma (`min_kenar=8 px`, `max_alan_orani=0.60`), 224×224 RGB boyutlandırma ve sızıntısız stratifiye grup bölme (%80 / %10 / %10).

---

## Klasör Yapısı

```text
iha-kus-ayrimi/
├── notebooks/
│   └── veri_analizi_1.ipynb          # Faz 1: EDA, temizleme, pHash, kırpma ve stratifiye bölme
├── src/
│   ├── veri_yukleyici.py             # Birleşik ve LODO veri yükleyici, veri artırma
│   ├── modeller.py                   # Sıfırdan CNN, MobileNetV3-Large, EfficientNet-B0, ResNet-50
│   ├── metrikler.py                  # Accuracy, Precision, Recall, F1, ROC-AUC, FAR, grafikler
│   ├── egit_hog_svm.py               # Klasik temel çizgi (HOG + SVM) eğitimi
│   ├── egit_derin.py                 # Derin öğrenme modelleri eğitimi (AMP FP16 + Early Stopping)
│   ├── analiz_ve_gradcam.py          # Toplu tablolar, hata analizi ve Grad-CAM ısı haritaları
│   └── egit_genelleme_iyilestirme.py # Bulanıklık/ölçek artırımlı genelleme iyileştirme deneyi
├── rapor_ciktilari/
│   ├── ayrim_listesi.csv             # Temiz ve sızıntısız bölünme tablosu
│   └── faz2/                         # Birleşik, LODO (VS1/VS2/VS3), özet grafikler ve Grad-CAM
├── rapor_gorselleri/                 # Faz 1 görselleri (gorsel1..gorsel7)
├── requirements.txt
└── README.md
```

---

## Kurulum ve Çalıştırma

### 1. Ortam Kurulumu (Python 3.11 + CUDA 12.1)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. Ön İşleme (Faz 1)
Ham veri setlerini `data/veri_seti_1`, `data/veri_seti_2` ve `data/veri_seti_3` klasörlerine yerleştirdikten sonra `notebooks/veri_analizi_1.ipynb` defterini çalıştırın.

### 3. Model Eğitimi ve Değerlendirme (Faz 2)
```bash
# Klasik temel çizgi (HOG + SVM)
python src/egit_hog_svm.py --duzen birlesik

# Derin öğrenme modelleri (duzen: birlesik | lodo_vs1 | lodo_vs2 | lodo_vs3)
python src/egit_derin.py --model mobilenet_v3 --duzen birlesik --epoch 15 --batch_size 64
python src/egit_derin.py --model efficientnet_b0 --duzen birlesik --epoch 15 --batch_size 64
python src/egit_derin.py --model resnet50 --duzen birlesik --epoch 15 --batch_size 32
python src/egit_derin.py --model sifirdan_cnn --duzen birlesik --epoch 20 --batch_size 64

# Toplu karşılaştırma grafikleri, hata analizi ve Grad-CAM
python src/analiz_ve_gradcam.py

# Alan-genelleme iyileştirme deneyi (bulanıklık + ölçek artırımı + label smoothing)
python src/egit_genelleme_iyilestirme.py --duzen lodo_vs2 --epoch 15 --batch_size 64
```

---

## Özet Sonuçlar

### Birleşik Test Kümesi (n = 2.652)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FAR (Yanlış Alarm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HOG + SVM** *(klasik / uygun olmayan)* | %81,18 | %79,71 | %66,19 | 0,7232 | 0,8779 | %9,96 |
| **Sıfırdan CNN** *(ön eğitimsiz)* | %90,61 | %82,80 | %94,31 | 0,8818 | 0,9705 | %11,58 |
| **MobileNetV3-Large** *(ImageNet)* | %99,36 | %98,79 | %99,49 | 0,9914 | 0,9996 | %0,72 |
| **EfficientNet-B0** *(ImageNet)* | %99,32 | %98,50 | **%99,70** | 0,9909 | **0,9999** | %0,90 |
| **ResNet-50** *(ImageNet)* | **%99,40** | **%98,89** | %99,49 | **%99,19** | 0,9997 | **%0,66** |

### Veri Setleri Arası Genelleme — 3 Katlı LODO Ortalaması
| Model | Ort. Accuracy | Ort. F1 | Ort. ROC-AUC | Ort. FAR |
| :--- | :---: | :---: | :---: | :---: |
| **HOG + SVM** | %48,20 | 0,1928 | 0,4992 | %19,15 |
| **Sıfırdan CNN** | %50,34 | 0,3451 | 0,5464 | %33,22 |
| **MobileNetV3-Large** | **%62,18** | **0,3814** | **0,7117** | **%8,99** |
| **EfficientNet-B0** | %58,08 | 0,3165 | 0,6575 | %11,29 |
| **ResNet-50** | %56,65 | 0,2719 | 0,6552 | %10,49 |

### Alan-Genelleme İyileştirme Deneyi (MobileNetV3 vs. MobileNetV3-DG)
*Eğitime `GaussianBlur`, `RandomResizedCrop`, `RandomGrayscale`, `RandomErasing` ve `LabelSmoothing=0.1` eklenmiştir.*

| LODO Katı | Standart Acc / F1 / FAR | İyileştirilmiş (DG) Acc / F1 / FAR | Temel Etki |
| :--- | :---: | :---: | :--- |
| **LODO — VS1** | %44,88 / 0,4221 / %10,11 | **%45,12** / 0,4188 / **%7,96** | Yanlış alarm **%21,3 azaldı**, Precision %90,0’a çıktı |
| **LODO — VS2** | %62,05 / 0,3130 / %10,46 | **%63,11** / 0,3035 / **%7,67** | Yanlış alarm **%26,7 azaldı**, Precision +5,7 puan |
| **LODO — VS3** | %79,60 / 0,4092 / %6,41 | %74,82 / **0,4249** / %15,46 | Recall **%31,4 → %41,3** (+9,9 puan), F1 arttı (FAR–Recall ödünleşimi) |

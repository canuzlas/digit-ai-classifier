# 🎯 MNIST Rakam Tanıma Projesi - Çalıştırma Rehberi

Bu dosya, projeyi adım adım çalıştırmanız için detaylı talimatlar içerir.

---

## 📅 1. Gün - Proje Kurulumu (5-10 dakika)

### ✅ Adım 1: Sanal Ortam Oluştur

```bash
# Sanal ortam oluştur
python3 -m venv venv

# Aktif et (macOS/Linux)
source venv/bin/activate

# Aktif et (Windows)
venv\Scripts\activate
```

**Terminal'de `(venv)` görüyorsanız başarılı! ✅**

### ✅ Adım 2: pip'i Güncelle

```bash
pip install --upgrade pip setuptools wheel
```

### ✅ Adım 3: Kütüphaneleri Yükle

```bash
pip install -r requirements.txt
```

**Not:** Bu işlem 5-10 dakika sürebilir. TensorFlow gibi büyük kütüphaneleri indirir.

### ✅ Adım 4: Kurulumu Test Et

```bash
python -c "import tensorflow as tf; print('✅ TensorFlow:', tf.__version__)"
```

---

## 📅 2-3. Gün - Veri Keşfi (30-60 dakika)

### 🔹 Jupyter Notebook'u Başlat

```bash
jupyter notebook notebooks/01_explore_mnist.ipynb
```

**Notebook'ta yapılacaklar:**
1. MNIST veri setini yükle
2. Örnek görselleri incele
3. Sınıf dağılımını analiz et
4. Veriyi normalize et
5. CNN için şekillendir

**Tüm hücreleri çalıştır:** Cell → Run All

---

## 📅 4-5. Gün - Model Eğitimi (10-15 dakika)

### 🚀 Modeli Eğit

```bash
python src/train_model.py
```

**Beklenen çıktı:**
```
==============================================================
🧠 MNIST Rakam Tanıma - CNN Model Eğitimi
==============================================================

📥 MNIST veri seti yükleniyor...
✅ Veri yüklendi!
   - Eğitim seti: (60000, 28, 28, 1)
   - Test seti: (10000, 28, 28, 1)

🏗️  CNN modeli oluşturuluyor...
✅ Model oluşturuldu!

🚀 Model eğitimi başlıyor... (Epochs: 10)
Epoch 1/10 ...
...
✅ Model eğitimi tamamlandı!

🎯 Test Sonuçları:
   - Test Loss: 0.0450
   - Test Accuracy: 98.52%

💾 Model kaydedildi: saved_models/mnist_cnn.h5

🎉 TÜM İŞLEMLER TAMAMLANDI!
```

**Oluşturulan dosyalar:**
- `saved_models/mnist_cnn.h5` - Final model
- `saved_models/mnist_cnn_best.h5` - En iyi checkpoint
- `data/training_history.png` - Eğitim grafikleri

---

## 📅 6. Gün - Model Değerlendirmesi (5 dakika)

### 📊 Detaylı Analiz

```bash
python src/evaluate_model.py
```

**Çıktılar:**
- Confusion matrix (`data/confusion_matrix.png`)
- Sınıf bazlı doğruluk (`data/per_class_accuracy.png`)
- Tahmin örnekleri (`data/prediction_samples.png`)
- Yanlış tahminler (`data/misclassified_samples.png`)
- Detaylı classification report (terminalde)

---

## 📅 7. Gün - Streamlit Uygulaması (Anında)

### 🎨 Web Arayüzünü Başlat

```bash
streamlit run app/streamlit_app.py
```

**Tarayıcıda:** `http://localhost:8501`

### 🖌️ Nasıl Kullanılır?

1. Siyah tuval üzerine beyaz fırça ile rakam çiz
2. **"🔮 Tahmini Yap"** butonuna tıkla
3. Sağda tahmin sonucunu ve olasılık grafiğini gör
4. **"🗑️ Temizle"** ile yeni rakam çiz

---

## 🧪 Ek: Tekil Görüntü Tahmini

### Rastgele MNIST Örneği

```bash
python src/predict_digit.py
```

### Kendi Görüntünü Test Et

```bash
python src/predict_digit.py --image /path/to/your/digit.png
```

**Not:** Görüntü gereksinimleri:
- Tercihen 28x28 piksel (otomatik resize edilir)
- Siyah zemin üzerine beyaz rakam
- PNG veya JPG formatı

---

## 🐛 Sorun Giderme

### ❌ TensorFlow yüklenemiyor

**macOS (Apple Silicon M1/M2):**
```bash
pip install tensorflow-macos
pip install tensorflow-metal
```

**Windows/Linux:**
```bash
pip install tensorflow
```

### ❌ Streamlit canvas çalışmıyor

```bash
pip uninstall streamlit-drawable-canvas
pip install streamlit-drawable-canvas==0.9.3
```

### ❌ Model dosyası bulunamadı

Önce modeli eğittiğinizden emin olun:
```bash
python src/train_model.py
```

### ❌ CUDA/GPU hatası

CPU üzerinde çalıştırmak için:
```bash
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
```

---

## 📊 Beklenen Performans

| Metrik | Değer |
|--------|-------|
| Train Accuracy | ~99.5% |
| Validation Accuracy | ~98.8% |
| Test Accuracy | ~98.5% |
| Eğitim Süresi | 5-10 dakika |
| Tahmin Süresi | <100ms |

---

## 🎯 Sonraki Adımlar

### 📅 8. Gün - GitHub Yayını

```bash
# Git başlat
git init

# Dosyaları ekle
git add .

# Commit
git commit -m "Initial commit: MNIST digit classifier project"

# GitHub'a push (önce repo oluştur)
git remote add origin https://github.com/<username>/digit-ai-classifier.git
git branch -M main
git push -u origin main
```

### 📅 9-10. Gün - İyileştirmeler

#### 🔹 Data Augmentation
```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1
)
```

#### 🔹 Model Karşılaştırma
- CNN vs Dense Neural Network
- Farklı mimariler (ResNet, VGG-style)
- Ensemble modeller

#### 🔹 Deployment
- **Streamlit Cloud**: Ücretsiz hosting
- **HuggingFace Spaces**: AI modelleri için
- **Docker**: Container ile deploy

---

## 📚 Ek Kaynaklar

- [TensorFlow Documentation](https://www.tensorflow.org/tutorials)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/)
- [CNN Architectures](https://cs231n.github.io/)

---

## ✅ Proje Tamamlama Checklist

- [x] Proje yapısı oluşturuldu
- [x] Sanal ortam kuruldu
- [x] Kütüphaneler yüklendi
- [ ] Jupyter notebook çalıştırıldı
- [ ] Model eğitildi
- [ ] Model değerlendirildi
- [ ] Streamlit uygulaması test edildi
- [ ] GitHub'a yüklendi
- [ ] README güncellendi

---

**İyi çalışmalar! 🚀**

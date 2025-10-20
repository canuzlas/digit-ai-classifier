# 📝 MNIST Digit Classifier - Hızlı Komutlar

## 🚀 Başlangıç

```bash
# Otomatik kurulum (macOS/Linux)
./setup.sh

# Manuel kurulum
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

## 🎯 Ana Komutlar

### Model Eğitimi
```bash
python src/train_model.py
```
- ⏱️ Süre: ~5-10 dakika
- 📊 Çıktı: `saved_models/mnist_cnn.h5`
- 📈 Grafikler: `data/training_history.png`

### Model Değerlendirmesi
```bash
python src/evaluate_model.py
```
- 📊 Confusion matrix
- 📈 Sınıf bazlı performans
- ❌ Yanlış tahminler

### Streamlit Uygulaması
```bash
streamlit run app/streamlit_app.py
```
- 🌐 URL: http://localhost:8501
- ✏️ Rakam çiz ve tahmin al!

### Jupyter Notebook
```bash
jupyter notebook notebooks/01_explore_mnist.ipynb
```
- 📊 Veri keşfi ve analiz

### Tekil Tahmin
```bash
# MNIST'ten rastgele
python src/predict_digit.py

# Kendi görüntünle
python src/predict_digit.py --image /path/to/digit.png
```

## 🐛 Sorun Giderme

### TensorFlow Hatası
```bash
# macOS M1/M2
pip install tensorflow-macos tensorflow-metal

# Diğer sistemler
pip install tensorflow
```

### Streamlit Canvas Hatası
```bash
pip uninstall streamlit-drawable-canvas
pip install streamlit-drawable-canvas==0.9.3
```

### Sanal Ortam Aktif Değil
```bash
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate     # Windows
```

### Model Bulunamadı
```bash
# Önce modeli eğit
python src/train_model.py
```

## 📊 Dosya Konumları

```
saved_models/
├── mnist_cnn.h5          # Final model
└── mnist_cnn_best.h5     # En iyi checkpoint

data/
├── training_history.png       # Eğitim grafikleri
├── confusion_matrix.png       # Confusion matrix
├── per_class_accuracy.png     # Sınıf performansı
├── prediction_samples.png     # Tahmin örnekleri
└── misclassified_samples.png  # Yanlış tahminler
```

## 🔥 Popüler İş Akışı

```bash
# 1. Kurulum
./setup.sh

# 2. Veri keşfi (opsiyonel)
jupyter notebook notebooks/01_explore_mnist.ipynb

# 3. Model eğitimi
python src/train_model.py

# 4. Model değerlendirme
python src/evaluate_model.py

# 5. Web uygulaması
streamlit run app/streamlit_app.py
```

## 📦 Versiyon Kontrolü

```bash
# Python versiyonu
python --version  # 3.8+

# TensorFlow versiyonu
python -c "import tensorflow as tf; print(tf.__version__)"

# Tüm paketler
pip list
```

## 🧹 Temizlik

```bash
# Önbellek temizliği
find . -type d -name "__pycache__" -exec rm -r {} +
find . -type f -name "*.pyc" -delete

# Sanal ortamı sil
rm -rf venv

# Oluşturulan dosyaları sil
rm -rf data/*.png
rm -rf saved_models/*.h5
```

## 🆘 Yardım

```bash
# Script yardımı
python src/train_model.py --help
python src/predict_digit.py --help

# Dokümantasyon
cat README.md
cat SETUP.md
```

## 🌐 Deployment

### Streamlit Cloud
```bash
# GitHub'a push
git add .
git commit -m "Ready for deployment"
git push origin main

# Streamlit Cloud'da:
# 1. streamlit.io/cloud
# 2. New app → GitHub repo seç
# 3. app/streamlit_app.py seç
# 4. Deploy!
```

### Docker (Gelişmiş)
```bash
# Dockerfile oluştur
# docker build -t mnist-classifier .
# docker run -p 8501:8501 mnist-classifier
```

---

**Son Güncelleme:** 20 Ekim 2025

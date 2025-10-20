"""
MNIST Rakam Tanıma - Tekil Görüntü Tahmini
==========================================
Bu script, tek bir görüntü için rakam tahmini yapar.

Kullanım:
    python src/predict_digit.py
    python src/predict_digit.py --image path/to/image.png
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import mnist
import cv2
import argparse
import os
from PIL import Image


def load_trained_model(model_path='saved_models/mnist_cnn.h5'):
    """Eğitilmiş modeli yükle"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ Model dosyası bulunamadı: {model_path}")
    
    model = load_model(model_path)
    return model


def preprocess_mnist_sample(image):
    """MNIST veri setinden alınan görüntüyü işle"""
    # Normalizasyon
    image = image.astype('float32') / 255.0
    # Şekillendirme
    image = image.reshape(1, 28, 28, 1)
    return image


def preprocess_custom_image(image_path):
    """Kullanıcı tarafından yüklenen görüntüyü işle"""
    # Görüntüyü oku
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if image is None:
        raise ValueError(f"❌ Görüntü okunamadı: {image_path}")
    
    # 28x28 boyutuna getir
    image = cv2.resize(image, (28, 28))
    
    # Ters çevir (MNIST siyah zemin üzerine beyaz rakam)
    image = 255 - image
    
    # Normalizasyon
    image = image.astype('float32') / 255.0
    
    # Şekillendirme
    image = image.reshape(1, 28, 28, 1)
    
    return image


def predict_digit(model, image):
    """Görüntü için tahmin yap"""
    # Tahmin
    prediction = model.predict(image, verbose=0)
    predicted_digit = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    
    return predicted_digit, confidence, prediction[0]


def visualize_prediction(image, predicted_digit, confidence, probabilities):
    """Tahmin sonucunu görselleştir"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Görüntü
    ax1.imshow(image.reshape(28, 28), cmap='gray')
    ax1.set_title(f'Tahmin: {predicted_digit}\nGüven: {confidence:.2f}%', 
                  fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    # Olasılık dağılımı
    colors = ['red' if i != predicted_digit else 'green' for i in range(10)]
    bars = ax2.bar(range(10), probabilities * 100, color=colors, edgecolor='black')
    ax2.set_title('Sınıf Olasılıkları', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Rakam', fontsize=12)
    ax2.set_ylabel('Olasılık (%)', fontsize=12)
    ax2.set_xticks(range(10))
    ax2.grid(axis='y', alpha=0.3)
    
    # En yüksek değeri vurgula
    for i, (bar, prob) in enumerate(zip(bars, probabilities)):
        height = bar.get_height()
        if i == predicted_digit:
            ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{prob*100:.1f}%',
                    ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    plt.show()


def predict_from_mnist_test():
    """MNIST test setinden rastgele bir örnek için tahmin yap"""
    print("🎲 MNIST test setinden rastgele bir örnek seçiliyor...")
    
    # Test verilerini yükle
    (_, _), (X_test, y_test) = mnist.load_data()
    
    # Rastgele bir örnek seç
    idx = np.random.randint(0, len(X_test))
    image = X_test[idx]
    true_label = y_test[idx]
    
    print(f"✅ Örnek seçildi (Index: {idx}, Gerçek Label: {true_label})")
    
    # Görüntüyü işle
    processed_image = preprocess_mnist_sample(image)
    
    return processed_image, image, true_label


def predict_from_file(image_path):
    """Dosyadan görüntü yükleyip tahmin yap"""
    print(f"📁 Görüntü yükleniyor: {image_path}")
    
    # Görüntüyü işle
    processed_image = preprocess_custom_image(image_path)
    
    # Orijinal görüntüyü göstermek için
    original = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    original = cv2.resize(original, (28, 28))
    original = 255 - original
    
    print("✅ Görüntü başarıyla yüklendi ve işlendi!")
    
    return processed_image, original, None


def main():
    """Ana fonksiyon"""
    parser = argparse.ArgumentParser(description='MNIST Rakam Tahmini')
    parser.add_argument('--image', type=str, default=None,
                        help='Tahmin yapılacak görüntünün yolu')
    parser.add_argument('--model', type=str, default='saved_models/mnist_cnn.h5',
                        help='Kullanılacak model dosyasının yolu')
    
    args = parser.parse_args()
    
    print("="*60)
    print("🔮 MNIST Rakam Tahmini")
    print("="*60)
    
    # Modeli yükle
    print(f"\n🔄 Model yükleniyor: {args.model}")
    model = load_trained_model(args.model)
    print("✅ Model başarıyla yüklendi!")
    
    # Görüntüyü yükle
    if args.image:
        processed_image, original_image, true_label = predict_from_file(args.image)
    else:
        processed_image, original_image, true_label = predict_from_mnist_test()
    
    # Tahmin yap
    print("\n🔮 Tahmin yapılıyor...")
    predicted_digit, confidence, probabilities = predict_digit(model, processed_image)
    
    # Sonuçları yazdır
    print("\n" + "="*60)
    print("📊 SONUÇLAR")
    print("="*60)
    if true_label is not None:
        print(f"Gerçek Label: {true_label}")
        print(f"Tahmin: {predicted_digit}")
        print(f"Doğru mu?: {'✅ Evet' if predicted_digit == true_label else '❌ Hayır'}")
    else:
        print(f"Tahmin: {predicted_digit}")
    print(f"Güven: {confidence:.2f}%")
    print("\n📈 Tüm Sınıf Olasılıkları:")
    for digit, prob in enumerate(probabilities):
        bar = '█' * int(prob * 50)
        print(f"  {digit}: {bar} {prob*100:.2f}%")
    
    # Görselleştir
    visualize_prediction(original_image, predicted_digit, confidence, probabilities)


if __name__ == "__main__":
    main()

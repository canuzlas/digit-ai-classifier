"""
MNIST Rakam Tanıma - CNN Model Eğitimi
=======================================
Bu script, MNIST veri setini kullanarak bir CNN modeli eğitir.

Kullanım:
    python src/train_model.py
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os


def load_and_preprocess_data():
    """MNIST veri setini yükle ve ön işleme yap"""
    print("📥 MNIST veri seti yükleniyor...")
    
    # Veri setini yükle
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    
    # Normalizasyon: [0, 255] -> [0, 1]
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    
    # CNN için şekil dönüşümü: (samples, 28, 28) -> (samples, 28, 28, 1)
    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test = X_test.reshape(-1, 28, 28, 1)
    
    print(f"✅ Veri yüklendi!")
    print(f"   - Eğitim seti: {X_train.shape}")
    print(f"   - Test seti: {X_test.shape}")
    
    return (X_train, y_train), (X_test, y_test)


def build_cnn_model():
    """CNN modelini oluştur"""
    print("\n🏗️  CNN modeli oluşturuluyor...")
    
    model = Sequential([
        # İlk Convolutional Katman
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)),
        MaxPooling2D(pool_size=(2, 2)),
        
        # İkinci Convolutional Katman
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        
        # Üçüncü Convolutional Katman
        Conv2D(128, kernel_size=(3, 3), activation='relu'),
        
        # Flatten ve Dense Katmanlar
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),  # Overfitting'i önlemek için
        Dense(10, activation='softmax')  # 10 sınıf (0-9)
    ])
    
    # Modeli derle
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("✅ Model oluşturuldu!")
    print("\n📊 Model Özeti:")
    model.summary()
    
    return model


def train_model(model, X_train, y_train, X_test, y_test, epochs=10):
    """Modeli eğit"""
    print(f"\n🚀 Model eğitimi başlıyor... (Epochs: {epochs})")
    
    # Callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True,
        verbose=1
    )
    
    # Model kaydetme
    os.makedirs('saved_models', exist_ok=True)
    checkpoint = ModelCheckpoint(
        'saved_models/mnist_cnn_best.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    # Eğitim
    history = model.fit(
        X_train, y_train,
        batch_size=128,
        epochs=epochs,
        validation_split=0.1,
        callbacks=[early_stopping, checkpoint],
        verbose=1
    )
    
    print("\n✅ Model eğitimi tamamlandı!")
    
    return history


def evaluate_model(model, X_test, y_test):
    """Modeli test setinde değerlendir"""
    print("\n📈 Model test ediliyor...")
    
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    
    print(f"\n🎯 Test Sonuçları:")
    print(f"   - Test Loss: {test_loss:.4f}")
    print(f"   - Test Accuracy: {test_accuracy*100:.2f}%")
    
    return test_loss, test_accuracy


def plot_training_history(history):
    """Eğitim geçmişini görselleştir"""
    print("\n📊 Eğitim grafikleri oluşturuluyor...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy grafiği
    ax1.plot(history.history['accuracy'], label='Eğitim Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Validasyon Accuracy', linewidth=2)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend(loc='lower right')
    ax1.grid(alpha=0.3)
    
    # Loss grafiği
    ax2.plot(history.history['loss'], label='Eğitim Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Validasyon Loss', linewidth=2)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    
    # Grafiği kaydet
    os.makedirs('data', exist_ok=True)
    plt.savefig('data/training_history.png', dpi=300, bbox_inches='tight')
    print("✅ Grafik 'data/training_history.png' olarak kaydedildi!")
    
    plt.show()


def save_model(model, filename='saved_models/mnist_cnn.h5'):
    """Modeli kaydet"""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    model.save(filename)
    print(f"\n💾 Model kaydedildi: {filename}")


def main():
    """Ana fonksiyon"""
    print("="*60)
    print("🧠 MNIST Rakam Tanıma - CNN Model Eğitimi")
    print("="*60)
    
    # 1. Veri yükleme ve ön işleme
    (X_train, y_train), (X_test, y_test) = load_and_preprocess_data()
    
    # 2. Model oluşturma
    model = build_cnn_model()
    
    # 3. Model eğitimi
    history = train_model(model, X_train, y_train, X_test, y_test, epochs=10)
    
    # 4. Model değerlendirme
    test_loss, test_accuracy = evaluate_model(model, X_test, y_test)
    
    # 5. Eğitim geçmişini görselleştir
    plot_training_history(history)
    
    # 6. Modeli kaydet
    save_model(model)
    
    print("\n" + "="*60)
    print("🎉 TÜM İŞLEMLER TAMAMLANDI!")
    print("="*60)
    print(f"\n✅ Final Test Accuracy: {test_accuracy*100:.2f}%")
    print(f"✅ Model: saved_models/mnist_cnn.h5")
    print(f"✅ En iyi model: saved_models/mnist_cnn_best.h5")
    print(f"✅ Eğitim grafikleri: data/training_history.png")


if __name__ == "__main__":
    main()

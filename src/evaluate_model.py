"""
MNIST Rakam Tanıma - Model Değerlendirmesi
==========================================
Bu script, eğitilmiş modeli detaylı olarak değerlendirir.

Kullanım:
    python src/evaluate_model.py
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import mnist
from sklearn.metrics import confusion_matrix, classification_report
import os


def load_data():
    """MNIST test verilerini yükle"""
    print("📥 MNIST test verileri yükleniyor...")
    
    (_, _), (X_test, y_test) = mnist.load_data()
    
    # Normalizasyon ve şekillendirme
    X_test = X_test.astype('float32') / 255.0
    X_test = X_test.reshape(-1, 28, 28, 1)
    
    print(f"✅ Test verileri yüklendi: {X_test.shape}")
    
    return X_test, y_test


def load_trained_model(model_path='saved_models/mnist_cnn.h5'):
    """Eğitilmiş modeli yükle"""
    print(f"\n🔄 Model yükleniyor: {model_path}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ Model dosyası bulunamadı: {model_path}")
    
    model = load_model(model_path)
    print("✅ Model başarıyla yüklendi!")
    
    return model


def evaluate_model(model, X_test, y_test):
    """Modeli değerlendir"""
    print("\n📊 Model değerlendiriliyor...")
    
    # Test accuracy ve loss
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    
    print(f"\n🎯 Test Sonuçları:")
    print(f"   - Test Loss: {test_loss:.4f}")
    print(f"   - Test Accuracy: {test_accuracy*100:.2f}%")
    
    return test_loss, test_accuracy


def generate_predictions(model, X_test):
    """Tahminler oluştur"""
    print("\n🔮 Tahminler oluşturuluyor...")
    
    predictions = model.predict(X_test, verbose=0)
    y_pred = np.argmax(predictions, axis=1)
    
    print(f"✅ {len(y_pred)} tahmin oluşturuldu!")
    
    return y_pred, predictions


def plot_confusion_matrix(y_test, y_pred):
    """Confusion matrix oluştur ve görselleştir"""
    print("\n📉 Confusion matrix oluşturuluyor...")
    
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(10), yticklabels=range(10),
                cbar_kws={'label': 'Sayı'})
    plt.title('Confusion Matrix - MNIST Rakam Tanıma', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Tahmin Edilen Sınıf', fontsize=12)
    plt.ylabel('Gerçek Sınıf', fontsize=12)
    plt.tight_layout()
    
    # Kaydet
    os.makedirs('data', exist_ok=True)
    plt.savefig('data/confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("✅ Confusion matrix 'data/confusion_matrix.png' olarak kaydedildi!")
    
    plt.show()


def print_classification_report(y_test, y_pred):
    """Classification report yazdır"""
    print("\n📋 Detaylı Sınıflandırma Raporu:")
    print("="*60)
    
    report = classification_report(y_test, y_pred, 
                                    target_names=[str(i) for i in range(10)],
                                    digits=4)
    print(report)


def plot_per_class_accuracy(y_test, y_pred):
    """Her sınıf için doğruluk oranını görselleştir"""
    print("\n📊 Sınıf bazlı doğruluk hesaplanıyor...")
    
    accuracies = []
    for digit in range(10):
        mask = y_test == digit
        accuracy = np.mean(y_pred[mask] == y_test[mask])
        accuracies.append(accuracy * 100)
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(10), accuracies, color='skyblue', edgecolor='black', linewidth=1.5)
    
    # Her çubuğun üzerine değer yaz
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{accuracies[i]:.2f}%',
                ha='center', va='bottom', fontweight='bold')
    
    plt.title('Rakam Bazında Doğruluk Oranları', fontsize=14, fontweight='bold')
    plt.xlabel('Rakam', fontsize=12)
    plt.ylabel('Doğruluk (%)', fontsize=12)
    plt.ylim([90, 100])
    plt.xticks(range(10))
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    # Kaydet
    plt.savefig('data/per_class_accuracy.png', dpi=300, bbox_inches='tight')
    print("✅ Sınıf bazlı doğruluk grafiği 'data/per_class_accuracy.png' olarak kaydedildi!")
    
    plt.show()


def visualize_predictions(model, X_test, y_test, num_samples=20):
    """Rastgele örnekler için tahminleri görselleştir"""
    print(f"\n🎨 {num_samples} rastgele örnek için tahminler görselleştiriliyor...")
    
    # Rastgele indeksler seç
    indices = np.random.choice(len(X_test), num_samples, replace=False)
    
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    fig.suptitle('🔮 Model Tahminleri - Rastgele Örnekler', fontsize=16, fontweight='bold')
    
    for i, (ax, idx) in enumerate(zip(axes.flat, indices)):
        # Tahmin yap
        pred = model.predict(X_test[idx:idx+1], verbose=0)
        pred_class = np.argmax(pred)
        confidence = np.max(pred) * 100
        true_class = y_test[idx]
        
        # Görselleştir
        ax.imshow(X_test[idx].reshape(28, 28), cmap='gray')
        
        # Doğru/yanlış renk kodlaması
        color = 'green' if pred_class == true_class else 'red'
        ax.set_title(f'Gerçek: {true_class} | Tahmin: {pred_class}\n({confidence:.1f}%)',
                     fontsize=9, color=color, fontweight='bold')
        ax.axis('off')
    
    plt.tight_layout()
    
    # Kaydet
    plt.savefig('data/prediction_samples.png', dpi=300, bbox_inches='tight')
    print("✅ Tahmin örnekleri 'data/prediction_samples.png' olarak kaydedildi!")
    
    plt.show()


def find_misclassified(X_test, y_test, y_pred, num_samples=10):
    """Yanlış sınıflandırılmış örnekleri bul ve görselleştir"""
    print(f"\n❌ Yanlış sınıflandırılmış {num_samples} örnek bulunuyor...")
    
    # Yanlış tahminlerin indekslerini bul
    misclassified_idx = np.where(y_pred != y_test)[0]
    
    if len(misclassified_idx) == 0:
        print("✨ Hiç yanlış tahmin yok! Mükemmel model!")
        return
    
    print(f"   Toplam yanlış tahmin: {len(misclassified_idx)}")
    
    # Rastgele seç
    sample_idx = np.random.choice(misclassified_idx, 
                                  min(num_samples, len(misclassified_idx)), 
                                  replace=False)
    
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.suptitle('❌ Yanlış Sınıflandırılmış Örnekler', fontsize=16, fontweight='bold', color='red')
    
    for i, (ax, idx) in enumerate(zip(axes.flat, sample_idx)):
        ax.imshow(X_test[idx].reshape(28, 28), cmap='gray')
        ax.set_title(f'Gerçek: {y_test[idx]} → Tahmin: {y_pred[idx]}',
                     fontsize=10, fontweight='bold', color='red')
        ax.axis('off')
    
    plt.tight_layout()
    
    # Kaydet
    plt.savefig('data/misclassified_samples.png', dpi=300, bbox_inches='tight')
    print("✅ Yanlış tahminler 'data/misclassified_samples.png' olarak kaydedildi!")
    
    plt.show()


def main():
    """Ana fonksiyon"""
    print("="*60)
    print("📊 MNIST Model Değerlendirmesi")
    print("="*60)
    
    # 1. Veri yükleme
    X_test, y_test = load_data()
    
    # 2. Model yükleme
    model = load_trained_model()
    
    # 3. Model değerlendirme
    test_loss, test_accuracy = evaluate_model(model, X_test, y_test)
    
    # 4. Tahminler oluştur
    y_pred, predictions = generate_predictions(model, X_test)
    
    # 5. Confusion matrix
    plot_confusion_matrix(y_test, y_pred)
    
    # 6. Classification report
    print_classification_report(y_test, y_pred)
    
    # 7. Sınıf bazlı doğruluk
    plot_per_class_accuracy(y_test, y_pred)
    
    # 8. Tahmin örnekleri
    visualize_predictions(model, X_test, y_test, num_samples=20)
    
    # 9. Yanlış tahminler
    find_misclassified(X_test, y_test, y_pred, num_samples=10)
    
    print("\n" + "="*60)
    print("🎉 DEĞERLENDİRME TAMAMLANDI!")
    print("="*60)
    print(f"\n✅ Test Accuracy: {test_accuracy*100:.2f}%")
    print(f"✅ Tüm grafikler 'data/' klasörüne kaydedildi")


if __name__ == "__main__":
    main()

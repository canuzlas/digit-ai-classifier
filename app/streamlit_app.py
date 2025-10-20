"""
MNIST Rakam Tanıma - Streamlit Web Uygulaması
==============================================
El yazısı rakamları tanıyan interaktif web arayüzü.

Kullanım:
    streamlit run app/streamlit_app.py
"""

import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2
from PIL import Image
from streamlit_drawable_canvas import st_canvas
import os


# Sayfa yapılandırması
st.set_page_config(
    page_title="🧠 Rakam Tanıma AI",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_trained_model(model_path='saved_models/mnist_cnn.h5'):
    """Eğitilmiş modeli yükle (cache ile)"""
    if not os.path.exists(model_path):
        st.error(f"❌ Model dosyası bulunamadı: {model_path}")
        st.info("💡 Önce modeli eğitmeniz gerekiyor: `python src/train_model.py`")
        st.stop()
    
    model = load_model(model_path)
    return model


def preprocess_image(image_data):
    """Çizilen görüntüyü model için hazırla"""
    # Grayscale'e çevir
    if len(image_data.shape) == 3:
        image_data = cv2.cvtColor(image_data.astype('uint8'), cv2.COLOR_RGBA2GRAY)
    
    # 28x28 boyutuna getir
    image_resized = cv2.resize(image_data, (28, 28))
    
    # Normalizasyon
    image_normalized = image_resized.astype('float32') / 255.0
    
    # Şekillendirme
    image_reshaped = image_normalized.reshape(1, 28, 28, 1)
    
    return image_reshaped, image_resized


def predict_digit(model, image):
    """Rakam tahmini yap"""
    prediction = model.predict(image, verbose=0)
    predicted_digit = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    
    return predicted_digit, confidence, prediction[0]


def main():
    """Ana uygulama"""
    
    # Header
    st.title("🧠 El Yazısı Rakam Tanıma AI")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("📋 Bilgiler")
        st.info("""
        **Nasıl Kullanılır?**
        
        1. ✏️ Sağdaki alana bir rakam çizin (0-9)
        2. 🔮 "Tahmini Yap" butonuna tıklayın
        3. 📊 Sonuçları görün!
        4. 🗑️ "Temizle" ile yeni bir rakam çizin
        
        **Model Bilgileri:**
        - 🎯 MNIST veri seti
        - 🏗️ CNN (Convolutional Neural Network)
        - 📈 ~98%+ doğruluk oranı
        """)
        
        st.markdown("---")
        
        # Model seçimi
        st.subheader("⚙️ Ayarlar")
        model_option = st.selectbox(
            "Model Seçin:",
            ["mnist_cnn.h5", "mnist_cnn_best.h5"]
        )
        
        # Fırça kalınlığı
        stroke_width = st.slider("🖌️ Fırça Kalınlığı:", 5, 30, 15)
        
        st.markdown("---")
        st.markdown("Made with ❤️ using Streamlit")
    
    # Ana içerik
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("✏️ Buraya Bir Rakam Çizin")
        
        # Canvas (çizim alanı)
        canvas_result = st_canvas(
            fill_color="black",
            stroke_width=stroke_width,
            stroke_color="white",
            background_color="black",
            height=280,
            width=280,
            drawing_mode="freedraw",
            key="canvas"
        )
        
        # Butonlar
        col_btn1, col_btn2, col_btn3 = st.columns(3)
        
        with col_btn1:
            predict_button = st.button("🔮 Tahmini Yap", type="primary", use_container_width=True)
        
        with col_btn2:
            if st.button("🗑️ Temizle", use_container_width=True):
                st.rerun()
    
    with col2:
        st.subheader("📊 Tahmin Sonucu")
        
        # Placeholder'lar
        result_placeholder = st.empty()
        confidence_placeholder = st.empty()
        chart_placeholder = st.empty()
        
        # İlk durumda boş göster
        with result_placeholder:
            st.info("👈 Solda bir rakam çizin ve 'Tahmini Yap' butonuna basın")
    
    # Tahmin işlemi
    if predict_button and canvas_result.image_data is not None:
        # Çizim kontrolü
        if np.sum(canvas_result.image_data) == 0:
            st.warning("⚠️ Lütfen önce bir rakam çizin!")
        else:
            # Modeli yükle
            model_path = f"saved_models/{model_option}"
            model = load_trained_model(model_path)
            
            # Görüntüyü işle
            processed_image, resized_image = preprocess_image(canvas_result.image_data)
            
            # Tahmin yap
            predicted_digit, confidence, probabilities = predict_digit(model, processed_image)
            
            # Sonuçları göster
            with result_placeholder:
                st.success(f"# 🎯 {predicted_digit}")
                st.caption(f"Tahmin Edilen Rakam")
            
            with confidence_placeholder:
                st.metric("Güven Oranı", f"{confidence:.2f}%")
            
            with chart_placeholder:
                st.markdown("##### 📈 Olasılık Dağılımı")
                prob_dict = {str(i): float(probabilities[i] * 100) for i in range(10)}
                st.bar_chart(prob_dict, height=200)
            
            # Alt kısma detaylı bilgiler
            with st.expander("🔍 Detaylı Bilgiler"):
                col_detail1, col_detail2 = st.columns(2)
                
                with col_detail1:
                    st.markdown("**28x28 İşlenmiş Görüntü:**")
                    st.image(resized_image, width=150, caption="Model Girişi")
                
                with col_detail2:
                    st.markdown("**Tüm Sınıf Olasılıkları:**")
                    for digit in range(10):
                        prob = probabilities[digit] * 100
                        emoji = "✅" if digit == predicted_digit else "⬜"
                        st.write(f"{emoji} **{digit}:** {prob:.2f}%")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center'>
        <p>🚀 Powered by TensorFlow & Streamlit | 📊 Trained on MNIST Dataset</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

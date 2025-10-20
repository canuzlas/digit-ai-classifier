#!/bin/bash

# 🚀 MNIST Rakam Tanıma Projesi - Hızlı Başlangıç Scripti

echo "=================================="
echo "🧠 MNIST Digit Classifier"
echo "=================================="
echo ""

# Renk kodları
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# 1. Sanal ortam kontrolü
echo "📦 Adım 1: Sanal ortam kontrol ediliyor..."
if [ -d "venv" ]; then
    echo -e "${GREEN}✅ Sanal ortam bulundu!${NC}"
else
    echo -e "${YELLOW}⚠️  Sanal ortam bulunamadı. Oluşturuluyor...${NC}"
    python3 -m venv venv
    echo -e "${GREEN}✅ Sanal ortam oluşturuldu!${NC}"
fi

# 2. Sanal ortamı aktif et
echo ""
echo "🔄 Adım 2: Sanal ortam aktif ediliyor..."
source venv/bin/activate

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✅ Sanal ortam aktif!${NC}"
else
    echo -e "${RED}❌ Sanal ortam aktif edilemedi!${NC}"
    exit 1
fi

# 3. pip güncelleme
echo ""
echo "⬆️  Adım 3: pip güncelleniyor..."
pip install --upgrade pip setuptools wheel > /dev/null 2>&1
echo -e "${GREEN}✅ pip güncellendi!${NC}"

# 4. Bağımlılıkları yükleme kontrolü
echo ""
echo "📚 Adım 4: Kütüphaneler kontrol ediliyor..."

# TensorFlow var mı kontrol et
if python -c "import tensorflow" 2>/dev/null; then
    echo -e "${GREEN}✅ Kütüphaneler zaten yüklü!${NC}"
else
    echo -e "${YELLOW}⚠️  Kütüphaneler yükleniyor (bu 5-10 dakika sürebilir)...${NC}"
    pip install -r requirements.txt
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✅ Kütüphaneler başarıyla yüklendi!${NC}"
    else
        echo -e "${RED}❌ Kütüphane yükleme başarısız!${NC}"
        exit 1
    fi
fi

# 5. Kurulum testi
echo ""
echo "🧪 Adım 5: Kurulum test ediliyor..."
python -c "import tensorflow as tf; import numpy as np; import streamlit; print('✅ Test başarılı!'); print(f'  TensorFlow: {tf.__version__}'); print(f'  NumPy: {np.__version__}')" 2>/dev/null

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✅ Tüm testler başarılı!${NC}"
else
    echo -e "${YELLOW}⚠️  Bazı paketlerde sorun olabilir.${NC}"
fi

# 6. Sonraki adımlar
echo ""
echo "=================================="
echo "🎉 KURULUM TAMAMLANDI!"
echo "=================================="
echo ""
echo "📋 Sonraki Adımlar:"
echo ""
echo "1️⃣  Model Eğitimi:"
echo "    python src/train_model.py"
echo ""
echo "2️⃣  Model Değerlendirmesi:"
echo "    python src/evaluate_model.py"
echo ""
echo "3️⃣  Streamlit Uygulaması:"
echo "    streamlit run app/streamlit_app.py"
echo ""
echo "4️⃣  Jupyter Notebook:"
echo "    jupyter notebook notebooks/01_explore_mnist.ipynb"
echo ""
echo "=================================="
echo ""
echo "💡 Detaylı talimatlar için:"
echo "   cat SETUP.md"
echo ""

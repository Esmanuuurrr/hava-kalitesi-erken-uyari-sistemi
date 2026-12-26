# P11/G11 — Şehirlerde Hava Kalitesi Erken Uyarı Sistemi

Mersin, Adana, İstanbul ve Ankara için Open-Meteo saatlik hava kalitesi ve meteoroloji verilerinden ertesi günün PM2.5 düzeyini ve DSÖ'nün 24 saatlik 15 µg/m³ referansını aşma riskini tahmin eden karar destek projesi. Sınıflandırmada Recall önceliklendirilmiş ve belediye erken uyarısı için karar eşiği 0,35 olarak belirlenmiştir. Panel tıbbi veya sağlık önerisi sunmaz.

## Klasör yapısı

- `01_Veri/` — Ham saatlik veri, günlük özellik tablosu, veri sözlüğü ve veri edinme not defteri.
- `02_Kod/` — Veri hazırlama, keşifsel analiz ve modelleme not defterleri; `app.py`, bu README ve bağımlılık listesi.
- `03_Model/` — Eğitilmiş sınıflandırma/regresyon modeli ve karar eşiğini içeren `model.joblib`.
- `04_Rapor/` — `G11_FinalRapor.docx`, rapor PDF'i ve analiz grafikleri.
- `05_Sunum/` — 15 dakikalık sunum PDF'i.

## Kurulum ve çalıştırma

Python 3.10 veya üzeri önerilir. Komutları proje kök dizininden çalıştırın:

```powershell
Set-Location .\02_Kod
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Uygulama, `01_Veri/` ve `03_Model/` klasörlerini proje köküne göre bulur. Kök dizinindeki `01_Veri/ham_hava_verisi.csv`, `01_Veri/gunluk_hazir_veri.csv` ve `03_Model/model.joblib` dosyaları çalıştırma için gereklidir.

## Veri ve değerlendirme notu

Saatlik veri 1 Kasım 2024–15 Kasım 2026 dönemini ve dört il için 71.520 gözlemi kapsar. Günlük tabloda 1–3 günlük gecikmeler, takvim/mevsim, rüzgar ve resmi tatil özellikleri bulunur. Seçilen Random Forest sınıflandırıcının test Recall değeri 0,7415'tir; 0,35 eşikte Recall 0,8844'e yükselmiş, kaçırılan kirli gün sayısı 38'den 17'ye düşmüştür. Open-Meteo değerleri atmosferik model verisidir, resmi istasyon ölçümü değildir. Sonuçlar gözlemsel/karar destek amaçlıdır; nedensellik veya sağlık tavsiyesi olarak yorumlanmamalıdır.

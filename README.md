# Ege Bölgesi Deprem Analizi 🌍

AFAD deprem verilerini kullanarak Ege Bölgesi'ndeki depremleri analiz eden, **DBSCAN** ile bölgesel kümeleme yapan ve **Altair / Streamlit** ile etkileşimli olarak görselleştiren web uygulaması.

## 📂 Dosya Yapısı
- `app (1).py` — Streamlit arayüzü, veri görselleştirme ve analiz kodu
- `islenmis_deprem_verileri.csv` — Temizlenmiş ve analize hazır deprem veri seti
- `aylik_deprem_sayilari.csv` — Aylık bazda deprem sayıları özeti
- `requirements.txt` — Gerekli Python kütüphaneleri

## 🛠️ Kullanılan Teknolojiler
- Python
- Streamlit
- Pandas & NumPy
- scikit-learn (DBSCAN)
- Altair

## 🚀 Kurulum ve Çalıştırma
```bash
pip install -r requirements.txt
streamlit run "app (1).py"

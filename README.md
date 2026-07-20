# Sistem End-to-End Estimasi Harga Kendaraan Bekas - UAS Machine Learning
**Nama Mahasiswa:** [Isi Nama Kamu]  
**NIM:** 1002240029  
**Kasus Terpilih:** Kasus B — Regresi: Estimasi Harga Kendaraan Bekas  
**Dataset & Lisensi:** Public Domain / CC0 (Kaggle Car Price Prediction Dataset)

---

## 1. Spesifikasi Teknis Lingkungan Kerja
- **Versi Python:** 3.10+ (atau sesuaikan versi PC Anda)
- **Versi Scikit-Learn:** 1.3.2
- **Versi Pandas:** 2.2.1
- **Versi FastAPI:** 0.110.0

*Catatan Penting*: Dependensi pada lingkungan serving (`requirements-api.txt`) wajib dikunci (*pinned version*) secara mutlak demi menjamin stabilitas performa sistem produksi dan menghindari kerusakan fungsi (*breaking changes*) akibat pembaruan otomatis pustaka di masa mendatang, sedangkan lingkungan training diperbolehkan lebih fleksibel untuk kepentingan eksperimen pemodelan.

---

## 2. Cara Menjalankan Proyek Dari Nol

### Langkah 1: Persiapan Virtual Environment
Buka terminal/CMD di dalam folder utama proyek Anda, lalu jalankan:
```cmd
python -m venv venv
venv\Scripts\activate
# Chatbot Informasi Akademik UNRI
Proyek Matkul Sistem Cerdas

## Struktur Folder
```
chatbot_unri/
├── app.py              ← Entry point (jalankan ini untuk buka web)
├── chatbot.py          ← Logika NLP (jangan diubah dulu)
├── train.py            ← Script training model
├── requirements.txt    ← Daftar library
├── data/
│   └── dataset.csv     ← Dataset labeling (EDIT ini sesuai datamu)
├── model/
│   └── model.pkl       ← Otomatis dibuat saat training
└── templates/
    └── index.html      ← Tampilan web chatbot
```

## Langkah Menjalankan di VSCode

### 1. Install Python
Pastikan Python 3.9+ sudah terinstall.
Cek dengan: `python --version`

### 2. Buka Folder di VSCode
```
File → Open Folder → pilih folder chatbot_unri
```

### 3. Buka Terminal VSCode
```
Ctrl + ` (backtick)
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Training Model (WAJIB dilakukan pertama kali)
```bash
python train.py
```
Output yang diharapkan:
```
[TRAIN] Dataset: 60 baris, 20 intent
[EVAL] Akurasi Test Set : 85%
[SAVED] Model disimpan ke 'model/model.pkl'
Training selesai!
```

### 6. Jalankan Web Chatbot
```bash
python app.py
```
Lalu buka browser → http://127.0.0.1:5000

## Menambah Data Training
Edit file `data/dataset.csv`, tambahkan baris baru dengan format:
```
teks_input,intent,entitas,kategori,contoh_jawaban
Pertanyaan baru,nama_intent,,kategori,Jawaban chatbot
```
Setelah menambah data, jalankan ulang: `python train.py`

## Troubleshooting
| Error | Solusi |
|-------|--------|
| `ModuleNotFoundError` | Jalankan `pip install -r requirements.txt` |
| `FileNotFoundError: dataset.csv` | Pastikan file ada di folder `data/` |
| `FileNotFoundError: model.pkl` | Jalankan `python train.py` dulu |
| Port 5000 sudah dipakai | Ganti `port=5000` di `app.py` jadi `port=5001` |

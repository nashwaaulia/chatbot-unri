# train.py
from chatbot import ChatbotAkademikUNRI

if __name__ == "__main__":
    print("=" * 50)
    print("  TRAINING MODEL CHATBOT AKADEMIK UNRI (Enhanced)")
    print("=" * 50)

    # Pilih classifier: 'logreg', 'svm', 'rf'
    # 'svm' sering memberi akurasi lebih tinggi untuk teks pendek.
    bot = ChatbotAkademikUNRI(classifier='svm', use_stemming=True)
    
    akurasi = bot.train(tune_hyperparams=True)   # set False jika ingin cepat
    
    print("=" * 50)
    print(f"  Training selesai! Akurasi: {akurasi:.2%}")
    print("  Sekarang jalankan: python app.py")
    print("=" * 50)
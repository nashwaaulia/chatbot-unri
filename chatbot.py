# chatbot.py
# Logika utama NLP chatbot - Intent Classification (versi peningkatan akurasi)

import pandas as pd
import pickle
import re
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# =========================================================
# INISIALISASI STEMMER
# =========================================================

factory = StemmerFactory()
stemmer = factory.create_stemmer()

# =========================================================
# STOPWORDS BAHASA INDONESIA
# =========================================================

STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "ada", "adalah", "untuk",
    "pada", "tidak", "saya", "anda", "kami", "kita", "mereka", "dia", "kami",
    "bisa", "dapat", "bagaimana", "kapan", "dimana", "apakah", "akan", "sudah",
    "belum", "atau", "juga", "lebih", "paling", "sangat", "sekali", "ya", "iya",
    "dong", "deh", "nih", "kak", "bang", "pak", "bu", "mas", "mbak", "tolong",
    "minta", "ingin", "mau", "perlu", "boleh", "silakan", "coba", "lihat", "kasih",
    "bantu", "mohon", "terima", "kasih", "makasih", "trims", "ok", "oke", "okey",
    "oh", "begitu", "begini", "sih", "yah", "lho", "kan", "kok"
}

# =========================================================
# PREPROCESSING
# =========================================================

def preprocess(teks: str, use_stemming: bool = True) -> str:
    """
    Bersihkan teks:
    - lowercase
    - hapus tanda baca
    - hapus angka
    - hapus stopwords
    - stemming opsional
    """

    teks = str(teks).lower().strip()

    # hapus tanda baca
    teks = re.sub(r"[^\w\s]", " ", teks)

    # hapus angka
    teks = re.sub(r"\d+", "", teks)

    # rapikan spasi
    teks = re.sub(r"\s+", " ", teks).strip()

    # tokenisasi + hapus stopwords
    kata_kata = [
        w for w in teks.split()
        if w not in STOPWORDS_ID
    ]

    # stemming
    if use_stemming and kata_kata:
        kata_kata = [stemmer.stem(w) for w in kata_kata]

    return " ".join(kata_kata)


# =========================================================
# CLASS CHATBOT
# =========================================================

class ChatbotAkademikUNRI:

    MODEL_PATH = "model/model.pkl"
    DATA_PATH = "data/dataset.csv"

    def __init__(self, classifier='logreg', use_stemming=True):
        """
        classifier:
        - logreg
        - svm
        - rf
        """

        self.classifier_name = classifier
        self.use_stemming = use_stemming

        self.pipeline = None
        self.df_jawaban = None
        self.intent_labels = []
        self.best_params_ = {}

    # =====================================================
    # PILIH CLASSIFIER
    # =====================================================

    def _get_classifier(self):

        if self.classifier_name == 'logreg':

            return LogisticRegression(
                max_iter=2000,
                class_weight='balanced',
                random_state=42
            )

        elif self.classifier_name == 'svm':

            return LinearSVC(
                class_weight='balanced',
                random_state=42,
                max_iter=2000
            )

        elif self.classifier_name == 'rf':

            return RandomForestClassifier(
                class_weight='balanced',
                random_state=42,
                n_estimators=100
            )

        else:

            raise ValueError(
                "Classifier tidak dikenal. "
                "Pilih: 'logreg', 'svm', atau 'rf'"
            )

    # =====================================================
    # TRAIN MODEL
    # =====================================================

    def train(self, data_path: str = None, tune_hyperparams: bool = True):

        path = data_path or self.DATA_PATH

        if not os.path.exists(path):

            raise FileNotFoundError(
                f"Dataset tidak ditemukan di '{path}'."
            )

        # load dataset
        df = pd.read_csv(path)

        print(f"[TRAIN] Dataset: {len(df)} baris")
        print(f"[TRAIN] Total intent: {df['intent'].nunique()}")

        print("\n[TRAIN] Distribusi intent:")
        print(df['intent'].value_counts())

        # simpan jawaban per intent
        self.df_jawaban = (
            df.groupby("intent")["contoh_jawaban"]
            .first()
            .to_dict()
        )

        # preprocessing
        print("\n[TRAIN] Preprocessing teks...")

        X = df["teks_input"].apply(
            lambda t: preprocess(
                t,
                use_stemming=self.use_stemming
            )
        )

        y = df["intent"]

        self.intent_labels = list(y.unique())

        # split data
        try:

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42,
                stratify=y
            )

        except ValueError:

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42
            )

        # =================================================
        # PIPELINE
        # =================================================

        base_pipeline = Pipeline([
            (
                'tfidf',
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=5000,
                    sublinear_tf=True
                )
            ),
            (
                'clf',
                self._get_classifier()
            )
        ])

        # =================================================
        # HYPERPARAMETER TUNING
        # =================================================

        if tune_hyperparams:

            print("\n[TRAIN] Hyperparameter tuning...")

            param_grid = {
                'tfidf__ngram_range': [(1,1), (1,2)],
                'tfidf__max_features': [3000, 5000],
                'tfidf__sublinear_tf': [True, False],
            }

            # khusus logreg dan svm
            if self.classifier_name in ['logreg', 'svm']:

                param_grid['clf__C'] = [0.1, 1.0, 10.0]

            # khusus random forest
            if self.classifier_name == 'rf':

                param_grid = {
                    'tfidf__ngram_range': [(1,1), (1,2)],
                    'tfidf__max_features': [3000, 5000],
                    'clf__n_estimators': [100, 200],
                    'clf__max_depth': [10, 20, None]
                }

            grid = GridSearchCV(
                base_pipeline,
                param_grid,
                cv=3,
                scoring='accuracy',
                n_jobs=-1,
                verbose=1
            )

            grid.fit(X_train, y_train)

            self.pipeline = grid.best_estimator_

            self.best_params_ = grid.best_params_

            print(f"\n[TUNING] Best params:")
            print(self.best_params_)

            print(f"[TUNING] Best accuracy:")
            print(f"{grid.best_score_:.2%}")

        else:

            base_pipeline.fit(X_train, y_train)

            self.pipeline = base_pipeline

        # =================================================
        # EVALUASI
        # =================================================

        y_pred = self.pipeline.predict(X_test)

        akurasi = accuracy_score(y_test, y_pred)

        print(f"\n[EVAL] Akurasi Test Set: {akurasi:.2%}")

        print("\n[EVAL] Classification Report:")

        print(classification_report(
            y_test,
            y_pred,
            zero_division=0
        ))

        # =================================================
        # SIMPAN MODEL
        # =================================================

        os.makedirs("model", exist_ok=True)

        with open(self.MODEL_PATH, "wb") as f:

            pickle.dump({

                "pipeline": self.pipeline,
                "df_jawaban": self.df_jawaban,
                "intent_labels": self.intent_labels,
                "best_params": self.best_params_,
                "use_stemming": self.use_stemming

            }, f)

        print(f"\n[SAVED] Model disimpan ke '{self.MODEL_PATH}'")

        return akurasi

    # =====================================================
    # LOAD MODEL
    # =====================================================

    def load(self):

        if not os.path.exists(self.MODEL_PATH):

            raise FileNotFoundError(
                "Model tidak ditemukan. "
                "Jalankan training terlebih dahulu."
            )

        with open(self.MODEL_PATH, "rb") as f:

            data = pickle.load(f)

        self.pipeline = data["pipeline"]
        self.df_jawaban = data["df_jawaban"]
        self.intent_labels = data["intent_labels"]
        self.use_stemming = data.get("use_stemming", False)

        print("[INFO] Model berhasil dimuat.")

    # =====================================================
    # PREDICT INTENT
    # =====================================================

    def predict_intent(self, teks: str) -> dict:

        teks_bersih = preprocess(
            teks,
            use_stemming=self.use_stemming
        )

        intent = self.pipeline.predict(
            [teks_bersih]
        )[0]

        # probabilitas
        if hasattr(
            self.pipeline.named_steps['clf'],
            "predict_proba"
        ):

            proba = self.pipeline.predict_proba(
                [teks_bersih]
            )[0]

            confidence = float(max(proba))

        else:

            # LinearSVC tidak punya predict_proba
            confidence = 1.0

        return {
            "intent": intent,
            "confidence": confidence,
            "teks_asli": teks,
            "teks_preprocessed": teks_bersih
        }

    # =====================================================
    # CEK RELEVANSI PERTANYAAN
    # =====================================================

    def is_relevant_question(self, teks_bersih):

        # keyword akademik
        akademik_keywords = {
            "hai",
            "halo",
            "krs",
            "khs",
            "sks",
            "ipk",
            "ips",
            "ukt",
            "semester",
            "jadwal",
            "kuliah",
            "kelas",
            "beasiswa",
            "wisuda",
            "skripsi",
            "sidang",
            "yudisium",
            "registrasi",
            "transkrip",
            "mahasiswa",
            "kampus",
            "fakultas",
            "prodi",
            "nilai",
            "ujian",
            "dosen",
            "akademik",
            "unri",
            "pendaftaran",
            "snbp",
            "snbt",
            "mandiri",
            "cuti",
            "praktikum",
            "mbkm",
            "terima kasih", 
            "makasih"
        }

        tokens = teks_bersih.split()

        jumlah_cocok = 0

        for kata in tokens:

            # EXACT MATCH ONLY
            if kata in akademik_keywords:
                jumlah_cocok += 1

        # minimal 1 keyword cocok
        return jumlah_cocok >= 1

    # =====================================================
    # GET RESPONSE
    # =====================================================

    def get_response(
        self,
        teks: str,
        threshold: float = 0.30
    ) -> str:

        # preprocessing
        teks_bersih = preprocess(
            teks,
            use_stemming=self.use_stemming
        )

        print(f"\n[USER] {teks}")
        print(f"[PREPROCESS] {teks_bersih}")

        # =================================================
        # CEK RELEVANSI
        # =================================================

        relevan = self.is_relevant_question(
            teks_bersih
        )

        # jika di luar konteks
        if not relevan:

            return (
                "Maaf, pertanyaan tersebut berada di luar "
                "konteks layanan akademik UNRI. "
                "Silakan tanyakan seputar KRS, KHS, SKS, "
                "jadwal kuliah, beasiswa, registrasi, "
                "wisuda, dan layanan akademik lainnya."
            )

        # =================================================
        # PREDIKSI INTENT
        # =================================================

        hasil = self.predict_intent(teks)

        intent = hasil["intent"]
        confidence = hasil["confidence"]

        print(
            f"[PREDICT] Intent: {intent} | "
            f"Confidence: {confidence:.2%}"
        )

        # =================================================
        # CONFIDENCE RENDAH
        # =================================================

        if confidence < threshold:

            return (
                "Maaf, saya kurang memahami pertanyaan tersebut. "
                "Bisa diperjelas? "
                "Atau hubungi Biro Akademik UNRI di (0761) 63272."
            )

        # =================================================
        # AMBIL JAWABAN
        # =================================================

        jawaban = self.df_jawaban.get(intent, "")

        # =================================================
        # JIKA JAWABAN KOSONG
        # =================================================

        if not jawaban:

            return (
                "Maaf, informasi untuk pertanyaan ini "
                "belum tersedia."
            )

        return jawaban
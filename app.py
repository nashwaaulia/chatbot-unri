# app.py
# Web server Flask untuk chatbot akademik UNRI
#
# Cara menjalankan di VSCode:
#   1. Pastikan sudah training dulu: python train.py
#   2. Buka terminal VSCode  (Ctrl + `)
#   3. Ketik: python app.py
#   4. Buka browser → http://127.0.0.1:5000

from flask import Flask, request, jsonify, render_template
from chatbot import ChatbotAkademikUNRI

app = Flask(__name__)

# Load model saat server pertama kali dijalankan
print("[INFO] Memuat model chatbot...")
bot = ChatbotAkademikUNRI()
bot.load()
print("[INFO] Server siap. Buka http://127.0.0.1:5000")


@app.route("/")
def index():
    """Tampilkan halaman utama chatbot."""
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    """Endpoint API untuk menerima pesan dan mengembalikan jawaban."""
    data  = request.get_json()
    pesan = data.get("message", "").strip()

    if not pesan:
        return jsonify({"reply": "Pesan tidak boleh kosong.", "intent": ""})

    jawaban = bot.get_response(pesan)
    hasil   = bot.predict_intent(pesan)

    return jsonify({
        "reply":      jawaban,
        "intent":     hasil["intent"],
        "confidence": round(hasil["confidence"], 4)
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)

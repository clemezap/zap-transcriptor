#!/usr/bin/env python3
"""
Transcriptor de Audio en Español — Whisper + Flask
Ejecuta: python app.py
Abre automáticamente el navegador en http://localhost:5000
"""

import os
import sys
import tempfile
import threading
import webbrowser
from pathlib import Path
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = None  # Sin límite de tamaño de archivo

modelo_cache = {}


def verificar_dependencias():
    faltantes = []
    try:
        import whisper
    except ImportError:
        faltantes.append("openai-whisper")
    try:
        import flask
    except ImportError:
        faltantes.append("flask")

    if faltantes:
        print(f"[!] Instalando: {', '.join(faltantes)}")
        os.system(f"{sys.executable} -m pip install {' '.join(faltantes)} -q")
        print("[✓] Dependencias instaladas.\n")


def obtener_modelo(nombre: str):
    """Carga y cachea el modelo Whisper en memoria."""
    if nombre not in modelo_cache:
        import whisper
        print(f"[⏳] Cargando modelo '{nombre}'...")
        modelo_cache[nombre] = whisper.load_model(nombre)
        print(f"[✓] Modelo '{nombre}' listo.\n")
    return modelo_cache[nombre]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/transcribir", methods=["POST"])
def transcribir():
    if "file" not in request.files:
        return jsonify({"error": "No se recibió ningún archivo."}), 400

    archivo = request.files["file"]
    nombre_modelo = request.form.get("model", "large")

    if nombre_modelo not in {"tiny", "base", "small", "medium", "large"}:
        return jsonify({"error": f"Modelo inválido: {nombre_modelo}"}), 400

    if archivo.filename == "":
        return jsonify({"error": "Nombre de archivo vacío."}), 400

    sufijo = Path(archivo.filename).suffix.lower() or ".mp3"

    with tempfile.NamedTemporaryFile(delete=False, suffix=sufijo) as tmp:
        archivo.save(tmp.name)
        ruta_temp = tmp.name

    try:
        mb = os.path.getsize(ruta_temp) / (1024 ** 2)
        print(f"[→] Archivo  : {archivo.filename} ({mb:.1f} MB)")
        print(f"[→] Modelo   : {nombre_modelo}")

        modelo = obtener_modelo(nombre_modelo)

        print("[⏳] Transcribiendo...")
        resultado = modelo.transcribe(
            ruta_temp,
            language="es",
            task="transcribe",
            verbose=True,
            condition_on_previous_text=True,
            temperature=0.0,
            compression_ratio_threshold=2.4,
            no_speech_threshold=0.6,
            fp16=False,
        )

        texto = resultado["text"].strip()
        print(f"[✓] Listo — {len(texto):,} caracteres.\n")
        return jsonify({"texto": texto})

    except Exception as e:
        print(f"[ERROR] {e}")
        return jsonify({"error": str(e)}), 500

    finally:
        os.unlink(ruta_temp)


@app.route("/ping")
def ping():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    verificar_dependencias()

    print("=" * 50)
    print("  Transcriptor de Audio — Whisper + Flask")
    print("=" * 50)
    print("[i] Abriendo navegador en http://localhost:8000\n")

    # Abre el navegador automáticamente tras 1 segundo
    threading.Timer(1.0, lambda: webbrowser.open("http://localhost:5000")).start()

    app.run(host="0.0.0.0", port=8000, debug=False)
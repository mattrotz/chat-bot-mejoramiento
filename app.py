from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from flask import Flask, jsonify, render_template, request

from model import load_dataset, predict_text, train_model


app = Flask(__name__)

# Train once when the server starts so the model is ready for the chatbot.
ARTIFACTS = train_model()


def _workshop_answers() -> Dict[str, str]:
    """Ready-to-show answers for the workshop reflection questions."""
    return {
        "pregunta_1": (
            f"Casos mal clasificados en prueba: {ARTIFACTS.incorrect} "
            f"de {ARTIFACTS.test_size} registros."
        ),
        "pregunta_2": (
            "El modelo falla cuando la ironia depende de contexto implicito, "
            "del tono o de conocimiento externo que no aparece en el texto."
        ),
        "pregunta_3": (
            "No interpreta tono, gestos, sarcasmo ligero, ni sabe si una frase "
            "es literal o burlesca sin mas contexto."
        ),
        "pregunta_4": (
            "Las personas usan tono de voz, exageracion, emojis, historial de la "
            "conversacion y expectativas previas. Un modelo tradicional solo ve "
            "las palabras sueltas."
        ),
    }


@app.route("/")
def index():
    df = load_dataset()
    small_sample = df.sample(min(len(df), 5), random_state=1).to_dict("records")
    class_balance = {str(k): v for k, v in ARTIFACTS.class_balance.items()}

    return render_template(
        "index.html",
        dataset_size=len(df),
        class_balance=class_balance,
        accuracy=ARTIFACTS.accuracy,
        incorrect=ARTIFACTS.incorrect,
        test_size=ARTIFACTS.test_size,
        report=ARTIFACTS.report,
        sample_errors=ARTIFACTS.sample_errors,
        sample_texts=small_sample,
        answers=_workshop_answers(),
    )


@app.post("/predict")
def predict() -> Any:
    payload = request.get_json(silent=True) or {}
    text = (payload.get("message") or "").strip()
    if not text:
        return jsonify({"error": "El mensaje no puede estar vacio."}), 400

    prediction = predict_text(ARTIFACTS.pipeline, text)
    label = "ironico" if prediction["es_ironico"] == 1 else "no_ironico"
    confidence = prediction["prob_ironico"] if label == "ironico" else prediction["prob_no_ironico"]

    bot_reply = (
        "Detecto ironia o sarcasmo. El sentimiento real podria ser negativo o contrario a lo literal."
        if label == "ironico"
        else "No se detecta ironia. El texto parece literal."
    )

    return jsonify(
        {
            "label": label,
            "confidence": round(confidence, 3),
            "prob_ironico": round(prediction["prob_ironico"], 3),
            "prob_no_ironico": round(prediction["prob_no_ironico"], 3),
            "reply": bot_reply,
        }
    )


if __name__ == "__main__":
    host = "0.0.0.0" if "REPLIT" in str(Path.cwd()) else "127.0.0.1"
    app.run(host=host, port=8000, debug=True)

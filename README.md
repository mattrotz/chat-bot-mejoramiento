# Chatbot de ironia y sarcasmo

Pequeno chatbot Flask con modelo TF-IDF + Regresion Logistica para detectar ironia en frases en espanol. Usa el dataset `dataset_ironia_sarcasmo.xlsx` incluido en esta carpeta.

## Requisitos

- Python 3.10+
- Paquetes: `pip install -r requirements.txt`

## Ejecutar

```bash
cd Taller
python app.py
```

Abrir el navegador en `http://127.0.0.1:8000` y escribir frases para que el bot responda si detecta ironia.

## Que incluye

- Entrenamiento rapido al iniciar el servidor (dataset pequeno, tarda segundos).
- Panel con muestra del dataset, balance de clases y reporte de clasificacion.
- Resumen de errores de prueba y respuestas a las preguntas del taller.
- Front estilo chat que responde con la probabilidad de ironia.

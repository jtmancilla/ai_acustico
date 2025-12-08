#!/usr/bin/env python3
"""
Análisis de estrés y sentimiento en audio usando solo OpenAI (gpt-4o-audio-preview).
- Sin procesamiento de señal externo.
- Envía el audio en base64 y realiza In-Context Learning con un prompt forense.
- Devuelve JSON puro con eventos de estrés.

Uso:
  python llm_audio_stress.py --audio path/a/archivo.mp3
Requiere:
  export OPENAI_API_KEY="tu_api_key"
"""

import argparse
import base64
import json
import os
from pathlib import Path
from typing import Any, Dict

from openai import OpenAI


SYSTEM_PROMPT = """Eres un analista forense acústico experto.
Debes escuchar el audio y marcar solo momentos con ESTRÉS, ENOJO o FRUSTRACIÓN.
Ignora conversación normal.
Para cada segmento con tensión:
- Estima start_time y end_time (MM:SS aprox).
- Clasifica sentimiento (ej. Hostile, Nervous, Sarcastic).
- Asigna intensidad 1-10.
- Explica brevemente por qué (ej. voz se quiebra, grito, respiración agitada).
Responde SOLO en JSON con el esquema solicitado.
"""


def encode_audio_base64(path: Path) -> str:
    """Lee el audio binario y lo codifica en base64 (texto)."""
    with path.open("rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def analyze_audio_with_llm(audio_path: Path) -> Dict[str, Any]:
    """Envía el audio a gpt-4o-audio-preview con un prompt forense y retorna JSON."""
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    audio_b64 = encode_audio_base64(audio_path)

    # Prepara el mensaje multimodal con audio en base64
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": audio_b64,
                        "format": audio_path.suffix.lstrip(".") or "mp3",
                    },
                },
                {
                    "type": "text",
                    "text": (
                        "Analiza el audio. Devuelve JSON con: "
                        '{"status":"success","file_name":"...","analysis":{'
                        '"overall_sentiment":"...",'
                        '"stress_events":[{"start":"MM:SS","end":"MM:SS","type":"High Stress",'
                        '"sentiment":"Anger","description":"User raised voice."}]}}'
                    ),
                },
            ],
        },
    ]

    # Llamada al modelo (audio preview)
    response = client.responses.create(
        model="gpt-4o-audio-preview",
        messages=messages,
        # Pedimos que el modelo devuelva JSON puro (sin markdown)
        response_format={"type": "json_object"},
    )

    # El contenido viene en response.output_text; parseamos a dict
    output_text = response.output_text
    try:
        data = json.loads(output_text)
    except Exception:
        # Si falla parsing, devolvemos un formato de error.
        data = {
            "status": "error",
            "file_name": audio_path.name,
            "raw_model_output": output_text,
            "message": "No se pudo parsear JSON devuelto por el modelo.",
        }
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Análisis de estrés/sentimiento con OpenAI audio (ICL).")
    parser.add_argument("--audio", "-i", required=True, help="Ruta al archivo de audio (mp3/wav/etc.)")
    parser.add_argument("--output", "-o", default="llm_audio_stress.json", help="Ruta del JSON de salida")
    args = parser.parse_args()

    audio_path = Path(args.audio)
    if not audio_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de audio: {audio_path}")

    result = analyze_audio_with_llm(audio_path)

    out_path = Path(args.output)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Análisis guardado en {out_path}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
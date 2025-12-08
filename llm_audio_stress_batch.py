"""
Procesamiento por lotes con OpenAI (gpt-4o-audio-preview):
- Lee todos los MP3/WAV de un directorio.
- Envía cada audio para análisis forense acústico (detectar estrés/tono).
- Guarda reporte JSON y gráfico.

Requisitos:
  pip install openai matplotlib
  export OPENAI_API_KEY="tu_api_key"
"""

import argparse
import base64
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
from openai import OpenAI

# Prompt reforzado para obligar JSON sin usar response_format
SYSTEM_PROMPT = """Eres un experto en análisis paralingüístico y forense de audio.
Tu objetivo es detectar ESTRÉS, IRA o NERVIOSISMO basado en la acústica (tono, velocidad, volumen).

Salida OBLIGATORIA: Un único objeto JSON válido.
NO incluyas bloques de código markdown (```json).
NO escribas texto introductorio.

Estructura requerida:
{
  "file_name": "nombre_archivo",
  "overall_sentiment": "Neutral/Anger/Stress/Panic",
  "stress_events": [
    {
      "start": "MM:SS",
      "end": "MM:SS",
      "type": "High Pitch/Shouting/Trembling",
      "sentiment": "Anger",
      "intensity": 8,
      "description": "Voz elevada repentina."
    }
  ]
}
"""

def encode_audio_base64(path: Path) -> str:
    """Codifica el audio a base64."""
    with path.open("rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def clean_json_response(text: str) -> str:
    """Limpia la respuesta del LLM si incluye bloques de código markdown."""
    text = text.strip()
    # Eliminar ```json al inicio y ``` al final si existen
    if text.startswith("```"):
        text = re.sub(r"^```(json)?", "", text, flags=re.IGNORECASE)
        text = text.rstrip("`")
    return text.strip()

def analyze_audio_with_llm(audio_path: Path, client: OpenAI) -> Dict[str, Any]:
    """Envía audio a gpt-4o-audio-preview sin forzar response_format."""
    audio_b64 = encode_audio_base64(audio_path)
    # Asegurar extensión soportada (DataCamp tutorial usa wav, pero mp3 funciona en base64)
    file_format = audio_path.suffix.lstrip(".").lower()
    if file_format not in ["wav", "mp3", "flac"]:
        file_format = "wav" # Fallback genérico

    try:
        completion = client.chat.completions.create(
            model="gpt-4o-audio-preview",
            modalities=["text"],  # Importante: Solo pedimos texto de vuelta
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Analiza acústicamente este archivo: {audio_path.name}"
                        },
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": audio_b64,
                                "format": file_format
                            }
                        }
                    ]
                }
            ],
            # ELIMINADO: response_format={"type": "json_object"} -> Esto causaba el error 400
            temperature=0.2  # Bajo para ser más determinista en el JSON
        )

        raw_content = completion.choices[0].message.content
        clean_content = clean_json_response(raw_content)
        
        try:
            data = json.loads(clean_content)
        except json.JSONDecodeError:
            # Si falla, guardamos lo que devolvió para debug
            print(f"Error de parseo JSON en {audio_path.name}")
            data = {
                "status": "parse_error",
                "raw_output": raw_content
            }

        # Inyectar nombre si falta
        if isinstance(data, dict) and "file_name" not in data:
            data["file_name"] = audio_path.name
        
        # Marcar éxito si hay análisis
        if isinstance(data, dict) and "stress_events" in data:
            data["status"] = "success"

    except Exception as e:
        print(f"!!! Error API en {audio_path.name}: {str(e)}")
        data = {
            "status": "error",
            "file_name": audio_path.name,
            "message": str(e),
        }
        
    return data

def save_report(report: Dict[str, Any], output_dir: Path, base_name: str) -> Path:
    report_path = output_dir / f"{base_name}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path

def save_plot(report: Dict[str, Any], output_dir: Path, base_name: str) -> Optional[Path]:
    if report.get("status") != "success":
        return None
        
    events = report.get("stress_events", [])
    if not events:
        return None

    # Crear gráfico simple
    try:
        fig, ax = plt.subplots(figsize=(10, max(3, 0.6 * len(events))))
        y_pos = list(range(len(events)))
        
        labels = []
        intensities = []
        colors = []

        for e in events:
            desc = f"{e.get('start')} | {e.get('sentiment')} ({e.get('type')})"
            labels.append(desc)
            intensities.append(float(e.get("intensity", 5)))
            
            # Color por intensidad
            if intensities[-1] > 7:
                colors.append('#d62728') # Rojo fuerte
            elif intensities[-1] > 4:
                colors.append('#ff7f0e') # Naranja
            else:
                colors.append('#2ca02c') # Verde

        ax.barh(y_pos, intensities, color=colors, alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Intensidad Emocional (1-10)")
        ax.set_title(f"Análisis Acústico: {base_name}")
        ax.set_xlim(0, 10)
        ax.grid(axis='x', linestyle='--', alpha=0.3)
        
        plt.tight_layout()
        plot_path = output_dir / f"{base_name}_analysis.png"
        fig.savefig(plot_path)
        plt.close(fig)
        return plot_path
    except Exception as e:
        print(f"Error generando gráfica para {base_name}: {e}")
        return None

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_dir", required=True)
    parser.add_argument("-o", "--output_dir", required=True)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted([p for p in input_dir.iterdir() if p.suffix.lower() in [".mp3", ".wav", ".m4a"]])
    print(f"Encontrados {len(files)} archivos de audio.")

    client = OpenAI()
    results = []

    for i, audio_path in enumerate(files, 1):
        print(f"[{i}/{len(files)}] Procesando: {audio_path.name} ...")
        res_data = analyze_audio_with_llm(audio_path, client)
        
        # Guardar
        save_report(res_data, output_dir, audio_path.stem)
        save_plot(res_data, output_dir, audio_path.stem)
        
        status = res_data.get("status", "unknown")
        print(f"   -> Resultado: {status}")
        
        results.append({
            "file": audio_path.name,
            "status": status,
            "overall_sentiment": res_data.get("overall_sentiment", "N/A")
        })

    summary_path = output_dir / "batch_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nFinalizado. Resumen en: {summary_path}")

if __name__ == "__main__":
    main()
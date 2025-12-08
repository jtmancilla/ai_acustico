"""Script rápido para auditar salidas del modelo de emoción HF.

Evalúa todos los MP3 de una carpeta, ejecuta el analyzer y produce un CSV con
distribución de etiquetas y confianza promedio por archivo.
"""

import argparse
import os
from typing import Dict, List

import pandas as pd

from src.analyzer import AcousticStressAnalyzer
from src.config_loader import load_config


EMOTION_LABELS: List[str] = [
    "angry",
    "calm",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised",
]


def summarize_file(df: pd.DataFrame, file_path: str) -> Dict:
    """Resume la distribución de emociones de un archivo procesado.

    Args:
        df: DataFrame devuelto por AcousticStressAnalyzer.
        file_path: Ruta del audio evaluado.

    Returns:
        Diccionario con conteos y confianza media por etiqueta.
    """
    if df.empty:
        return {"file": os.path.basename(file_path), "frames": 0, "status": "EMPTY"}

    counts = df["emotion_label"].value_counts()
    mean_conf = df.groupby("emotion_label")["emotion_conf"].mean()

    summary = {
        "file": os.path.basename(file_path),
        "frames": len(df),
        "status": "OK",
        "top_label": counts.idxmax(),
        "top_label_support": int(counts.max()),
        "top_label_mean_conf": float(mean_conf.get(counts.idxmax(), 0.0)),
    }

    for label in EMOTION_LABELS:
        summary[f"{label}_count"] = int(counts.get(label, 0))
        summary[f"{label}_mean_conf"] = float(mean_conf.get(label, 0.0))

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Auditoría rápida del modelo de emoción HF.")
    parser.add_argument("--input", "-i", required=True, help="Carpeta con archivos MP3")
    parser.add_argument(
        "--output_csv",
        "-o",
        default="emotion_audit.csv",
        help="Ruta del CSV de salida (por defecto: emotion_audit.csv)",
    )
    parser.add_argument(
        "--config",
        "-c",
        default=None,
        help="Ruta a config.yaml (opcional; usa la predeterminada si se omite)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    analyzer = AcousticStressAnalyzer(config)

    files = [
        os.path.join(args.input, f)
        for f in os.listdir(args.input)
        if f.lower().endswith(".mp3")
    ]
    if not files:
        print(f"No se encontraron MP3 en {args.input}")
        return

    summaries = []
    for path in files:
        print(f"Evaluando: {path}")
        df = analyzer.process_audio(path)
        summaries.append(summarize_file(df, path))

    df_out = pd.DataFrame(summaries)
    df_out.to_csv(args.output_csv, index=False)
    print(f"Reporte guardado en {args.output_csv}")
    print(df_out[["file", "top_label", "top_label_support", "top_label_mean_conf"]])


if __name__ == "__main__":
    main()

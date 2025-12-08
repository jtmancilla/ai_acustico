"""
Demostración paso a paso (1 solo audio) del pipeline:
- Lee config
- Extrae ventanas con solapamiento
- Calcula features, z-scores y estrés
- Genera reporte e imagen

Uso CLI:
  python demo_step_by_step.py -i data/raw_audio/Emotion_audio_dataset_mp3/movimientos_marzo_normal.mp3 -o demo_outputs

Uso en notebook:
  from demo_step_by_step import run_demo
  run_demo("data/raw_audio/Emotion_audio_dataset_mp3/movimientos_marzo_normal.mp3", "demo_outputs")
"""

import argparse
import os
from typing import Any, Dict, Optional

import pandas as pd

from src.analyzer import AcousticStressAnalyzer
from src.config_loader import load_config
from src.reporter import calculate_stress_index, generate_incident_report
from src.visualizer import plot_forensic_analysis


def describe_windows(df: pd.DataFrame, window_seconds: float, stride_seconds: float) -> None:
    """Imprime detalles de solapamiento y tiempos."""
    if df.empty:
        print("No se generaron ventanas (posible silencio).")
        return
    n = len(df)
    solapamiento = max(0.0, window_seconds - stride_seconds)
    print(f"\n--- Ventanas ---")
    print(f"Total de ventanas: {n}")
    print(f"Duración de ventana: {window_seconds:.2f}s  | Stride: {stride_seconds:.2f}s  | Solapamiento: {solapamiento:.2f}s")
    print("Primeras 5 ventanas (inicio, fin):")
    print(
        df[["time_sec", "duration"]]
        .rename(columns={"time_sec": "start_s"})
        .assign(end_s=lambda x: x["start_s"] + x["duration"])
        .head()
    )


def run_demo(audio_path: str, output_dir: str = "demo_outputs", config_path: Optional[str] = None) -> None:
    """Ejecuta el flujo paso a paso (pensado para notebook o CLI).

    Args:
        audio_path: Ruta al MP3 a analizar.
        output_dir: Carpeta donde guardar plot, JSON y CSV.
        config_path: Ruta opcional a config.yaml; si None usa la predeterminada.
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1) Cargar configuración
    config: Dict[str, Any] = load_config(config_path)
    audio_cfg = config["audio"]

    # 2) Analizar audio (extracción de features por ventana)
    analyzer = AcousticStressAnalyzer(config)
    df_raw = analyzer.process_audio(audio_path)
    if df_raw.empty:
        print("No se extrajeron ventanas (audio vacío o silencioso).")
        return

    describe_windows(df_raw, audio_cfg["window_seconds"], audio_cfg.get("stride_seconds", audio_cfg["window_seconds"]))

    # 3) Calcular índice de estrés con calibración dinámica + multiplicadores semánticos
    df_stress = calculate_stress_index(df_raw, config)
    print("\n--- Muestras de estrés (primeras 5) ---")
    print(
        df_stress[
            [
                "time_sec",
                "rms_energy",
                "pitch_hz",
                "emotion_label",
                "emotion_conf",
                "energy_z",
                "pitch_z",
                "acoustic_stress_index",
            ]
        ].head()
    )

    # 4) Generar reporte de incidentes
    report = generate_incident_report(df_stress, config)
    print("\n--- Reporte de incidentes ---")
    print(report)

    # 5) Guardar artefactos
    base = os.path.splitext(os.path.basename(audio_path))[0]
    plot_path = os.path.join(output_dir, f"{base}_analysis.png")
    plot_forensic_analysis(
        audio_path=audio_path,
        df=df_stress,
        output_path=plot_path,
        stress_threshold=config["incident"]["stress_threshold"],
        z_limit=config["calibration"]["z_score_threshold"],
        smoothing_window=int(config["incident"].get("smoothing_window", 3)),
        window_seconds=float(audio_cfg.get("window_seconds", 0)),
        stride_seconds=float(audio_cfg.get("stride_seconds", 0)),
    )
    report_path = os.path.join(output_dir, f"{base}_report.json")
    pd.Series(report).to_json(report_path, indent=2)
    csv_path = os.path.join(output_dir, f"{base}_windows.csv")
    df_stress.to_csv(csv_path, index=False)

    print(f"\nArtefactos guardados en {output_dir}:")
    print(f"- Plot:   {plot_path}")
    print(f"- Report: {report_path}")
    print(f"- CSV:    {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo paso a paso: cálculo de estrés acústico para un solo audio.")
    parser.add_argument("-i", "--input", required=True, help="Ruta al MP3 a analizar")
    parser.add_argument("-o", "--output_dir", default="demo_outputs", help="Carpeta de salida (plots y JSON)")
    parser.add_argument("-c", "--config", default=None, help="Ruta a config.yaml (opcional)")
    args = parser.parse_args()

    run_demo(args.input, args.output_dir, args.config)


if __name__ == "__main__":
    main()

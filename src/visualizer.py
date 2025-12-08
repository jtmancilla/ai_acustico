import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from typing import Optional


def plot_forensic_analysis(
    audio_path: str,
    df,
    output_path: Optional[str] = None,
    stress_threshold: float = 0.8,
    z_limit: float = 2.5,
    smoothing_window: int = 3,
    window_seconds: Optional[float] = None,
    stride_seconds: Optional[float] = None,
) -> None:
    """Visualiza espectrograma, estrés y z-scores con barras de emoción de fondo.

    Args:
        audio_path: Ruta al archivo de audio.
        df: DataFrame con columnas time_sec, duration, stress_trend, emotion_label.
        output_path: Ruta donde guardar la figura; si es None se muestra en pantalla.
        stress_threshold: Umbral de alerta de estrés.
        z_limit: Límite visual para z-scores.
        smoothing_window: Ventana usada en el índice suavizado (solo para título).
        window_seconds: Tamaño de ventana de análisis (para título).
        stride_seconds: Paso entre ventanas (para título).
    """

    y, sr = librosa.load(audio_path, sr=None, mono=True)

    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    S_dB = librosa.power_to_db(S, ref=np.max)

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(14, 10), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1]}
    )
    plt.subplots_adjust(hspace=0.12)

    # --- TOP PLOT: SPECTROGRAM ---
    librosa.display.specshow(S_dB, x_axis="time", y_axis="mel", sr=sr, fmax=8000, ax=ax1, cmap="magma")
    title_suffix = []
    if window_seconds:
        title_suffix.append(f"win={window_seconds:.2f}s")
    if stride_seconds:
        title_suffix.append(f"stride={stride_seconds:.2f}s")
    if smoothing_window:
        title_suffix.append(f"smooth={smoothing_window}")
    suffix = " | ".join(title_suffix)
    ax1.set_title(
        f"Forensic Spectral Analysis - {audio_path}" + (f" ({suffix})" if suffix else ""),
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_ylabel("Frequency (Hz)")
    ax1.label_outer()

    # --- MIDDLE PLOT: STRESS TREND ---
    def _emotion_color(label: str):
        lbl = (label or "").lower()
        if lbl in ["angry", "anger"]:
            return "#ff9999", 0.3
        if lbl in ["fear", "scared"]:
            return "#ffcc99", 0.3
        if lbl in ["sad", "sadness", "disgust"]:
            return "#99ccff", 0.2
        if lbl in ["happy", "happiness", "neutral"]:
            return "#ccffcc", 0.1
        return None

    # Pintar barras de fondo por emoción, agrupando tramos contiguos
    spans = []
    current = None
    for row in df.sort_values("time_sec").itertuples():
        color_alpha = _emotion_color(getattr(row, "emotion_label", ""))
        if not color_alpha:
            continue
        color, alpha = color_alpha
        start = float(row.time_sec)
        end = float(row.time_sec + row.duration)

        if current and current["color"] == color and start <= current["end"]:
            current["end"] = max(current["end"], end)
        else:
            if current:
                spans.append(current)
            current = {"start": start, "end": end, "color": color, "alpha": alpha}
    if current:
        spans.append(current)

    for span in spans:
        ax2.axvspan(
            span["start"],
            span["end"],
            color=span["color"],
            alpha=span["alpha"],
            zorder=0.5,
            linewidth=0,
        )

    ax2.plot(df["time_sec"], df["stress_trend"], color="#d62728", linewidth=2, label="Stress Index (Smoothed)")
    ax2.axhline(
        y=stress_threshold,
        color="gray",
        linestyle="--",
        alpha=0.7,
        label=f"Threshold ({stress_threshold})",
    )
    ax2.fill_between(
        df["time_sec"],
        df["stress_trend"],
        stress_threshold,
        where=(df["stress_trend"] >= stress_threshold),
        interpolate=True,
        color="red",
        alpha=0.3,
        label="Critical Zone",
    )

    ax2.set_title("Acoustic Stress Index & Emotion Detection", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Stress Index")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(bottom=-0.1, top=1.1)

    # --- BOTTOM PLOT: DYNAMIC BASELINE (Z-SCORES) ---
    if "energy_z" in df.columns and "pitch_z" in df.columns:
        ax3.plot(df["time_sec"], df["energy_z"], label="Energy Z", color="#1f77b4", alpha=0.8)
        ax3.plot(df["time_sec"], df["pitch_z"], label="Pitch Z", color="#2ca02c", alpha=0.8)
        ax3.axhline(0, color="black", linewidth=1, alpha=0.6, linestyle="--")
        ax3.axhline(z_limit, color="gray", linewidth=1, alpha=0.5, linestyle=":")
        ax3.axhline(-z_limit, color="gray", linewidth=1, alpha=0.5, linestyle=":")
        ax3.fill_between(
            df["time_sec"],
            z_limit,
            -z_limit,
            color="gray",
            alpha=0.05,
            label=f"|z| <= {z_limit}",
        )
        ax3.set_ylabel("Z-Score")
        ax3.set_title("Dynamic Baseline (Rolling Z-Scores)", fontsize=11, fontweight="bold")
        ax3.legend(loc="upper left")
        ax3.grid(True, alpha=0.3)

    ax3.set_xlabel("Time (s)")

    if output_path:
        plt.savefig(output_path)
        plt.close()
    else:
        plt.show()


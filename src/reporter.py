import numpy as np
import pandas as pd
from scipy.special import expit

from .calibration import AudioCalibrator


def _clip_z_score(z_value: float, limit: float) -> float:
    """Recorta el z-score para evitar valores extremos que dominen la métrica."""
    return float(np.clip(z_value, -limit, limit))


def calculate_stress_index(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Calcula el índice de estrés con calibración dinámica y multiplicadores semánticos.

    Usamos z-score por ventana para energía y pitch (maneja “loud talkers”) y
    aplicamos un multiplicador por etiqueta emocional para que Neutral no sume estrés.

    Args:
        df: DataFrame con columnas rms_energy, pitch_hz, emotion_conf, emotion_label.
        config: Configuración cargada desde YAML.

    Returns:
        DataFrame con columnas energy_z, pitch_z, acoustic_stress_index y stress_trend.
    """
    if df.empty:
        return df

    weights = config["weights"]
    emotion_multipliers = weights.get("emotion_multipliers", {})
    calib_cfg = config["calibration"]
    z_limit = calib_cfg.get("z_score_threshold", 2.5)

    energy_calibrator = AudioCalibrator(window_size=calib_cfg["history_window"])
    pitch_calibrator = AudioCalibrator(window_size=calib_cfg["history_window"])

    energy_z_scores = []
    pitch_z_scores = []
    stress_values = []

    for _, row in df.iterrows():
        energy = float(row.get("rms_energy", 0.0))
        pitch = row.get("pitch_hz")
        pitch_value = None if (pitch is None or np.isnan(pitch)) else float(pitch)

        label = str(row.get("emotion_label", "")).strip().lower() or "other"
        multiplier = emotion_multipliers.get(label, emotion_multipliers.get("other", 0.0))

        energy_z = _clip_z_score(energy_calibrator.get_normalized_score(energy), z_limit)
        pitch_z = _clip_z_score(pitch_calibrator.get_normalized_score(pitch_value), z_limit)

        emotion_component = float(row.get("emotion_conf", 0.0)) * weights["emotion_weight"] * multiplier
        stress_raw = (
            emotion_component
            + energy_z * weights["energy_weight"]
            + pitch_z * weights["pitch_weight"]
        )

        stress = float(expit(stress_raw))

        energy_z_scores.append(energy_z)
        pitch_z_scores.append(pitch_z)
        stress_values.append(stress)

    df = df.copy()
    df["energy_z"] = energy_z_scores
    df["pitch_z"] = pitch_z_scores
    df["acoustic_stress_index"] = stress_values

    smoothing_window = int(config.get("incident", {}).get("smoothing_window", 3))
    smoothing_window = max(1, smoothing_window)
    df["stress_trend"] = df["acoustic_stress_index"].rolling(
        window=smoothing_window, min_periods=1
    ).mean()
    return df


def generate_incident_report(df: pd.DataFrame, config: dict) -> dict:
    """Detecta incidentes aplicando inmunidad de arranque y reglas de persistencia.

    Pasos:
    - Ignora frames antes de warmup_seconds.
    - Construye islas contiguas sobre el umbral de estrés.
    - Filtra islas cortas (< min_event_duration).
    - Dominant emotion: moda de emotion_label dentro de cada isla.
    - CRITICAL si hay recurrencia (>= min_incident_count) o un evento sostenido
      (> sustained_event_threshold).

    Args:
        df: DataFrame con stress_trend, time_sec, duration, emotion_label.
        config: Configuración cargada desde YAML.

    Returns:
        Dict con status, incidents y max_stress.
    """
    if df.empty:
        return {"status": "NO_DATA", "incidents": []}

    incident_cfg = config.get("incident", {})
    calib_cfg = config.get("calibration", {})

    threshold = float(incident_cfg.get("stress_threshold", 0.8))
    min_event_duration = float(incident_cfg.get("min_event_duration", 2.5))
    min_incident_count = int(incident_cfg.get("min_incident_count", 2))
    sustained_event_threshold = float(incident_cfg.get("sustained_event_threshold", 5.0))
    warmup_seconds = float(calib_cfg.get("warmup_seconds", 3.0))

    # 1) Inmunidad de arranque: evitar picos al inicio del audio
    df_filtered = df[df["time_sec"] > warmup_seconds].copy()
    if df_filtered.empty:
        return {"status": "CLEAN", "max_stress": 0.0, "incidents": []}

    # 2) Frames sobre umbral
    high_stress_df = df_filtered[df_filtered["stress_trend"] >= threshold].copy()
    if high_stress_df.empty:
        return {
            "status": "CLEAN",
            "max_stress": round(float(df_filtered["stress_trend"].max()), 2),
            "incidents": [],
        }

    # 3) Islas contiguas de estrés
    high_stress_df = high_stress_df.sort_values("time_sec")
    islands = []
    current = None

    for row in high_stress_df.itertuples():
        start = float(row.time_sec)
        end = float(row.time_sec + row.duration)
        stress = float(row.stress_trend)

        if current is None:
            current = {"start": start, "end": end, "peak": stress}
            continue

        if start <= current["end"]:
            current["end"] = max(current["end"], end)
            current["peak"] = max(current["peak"], stress)
        else:
            islands.append(current)
            current = {"start": start, "end": end, "peak": stress}

    if current:
        islands.append(current)

    # 4) Filtrar islas cortas y calcular emoción dominante por isla
    filtered_islands = []
    for isl in islands:
        duration = isl["end"] - isl["start"]
        if duration >= min_event_duration:
            isl["duration"] = duration
            window_df = df_filtered[
                (df_filtered["time_sec"] >= isl["start"]) & (df_filtered["time_sec"] <= isl["end"])
            ]
            if not window_df.empty and "emotion_label" in window_df.columns:
                dominant = window_df["emotion_label"].mode()
                isl["dominant_emotion"] = str(dominant.iloc[0]) if not dominant.empty else "unknown"
            else:
                isl["dominant_emotion"] = "unknown"
            filtered_islands.append(isl)

    if not filtered_islands:
        return {
            "status": "CLEAN",
            "max_stress": round(float(df_filtered["stress_trend"].max()), 2),
            "incidents": [],
        }

    # 5) Reglas finales (OR logic)
    count = len(filtered_islands)
    max_duration = max(isl["duration"] for isl in filtered_islands)

    if count >= min_incident_count or (count == 1 and max_duration > sustained_event_threshold):
        return {
            "status": "CRITICAL",
            "incident_count": count,
            "incidents": filtered_islands,
            "max_stress": round(float(df_filtered["stress_trend"].max()), 2),
        }

    return {
        "status": "CLEAN",
        "max_stress": round(float(df_filtered["stress_trend"].max()), 2),
        "incidents": [],
    }

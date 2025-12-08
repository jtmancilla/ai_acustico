import os
import warnings
from typing import Any, Dict, List, Optional

import librosa
import numpy as np
import pandas as pd
from transformers import pipeline

from .config_loader import load_config

# Suprimimos warnings ruidosos de backends de audio.
warnings.filterwarnings("ignore")


class AcousticStressAnalyzer:
    """Extrae características crudas (RMS, pitch, emoción) sin reglas de negocio."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """Carga configuración y modelo de emoción.

        Args:
            config: Diccionario de configuración; si es None se carga desde YAML.
        """
        self.config = config or load_config()
        audio_cfg = self.config["audio"]

        self.window_seconds = float(audio_cfg["window_seconds"])
        self.stride_seconds = float(audio_cfg.get("stride_seconds", self.window_seconds))
        if self.stride_seconds <= 0:
            self.stride_seconds = self.window_seconds

        self.emotion_batch_size = max(1, int(audio_cfg.get("emotion_batch_size", 8)))
        self.max_segments = audio_cfg.get("max_segments")
        self.sample_rate = int(audio_cfg["sample_rate"])
        self.target_channel = int(audio_cfg.get("target_channel", 0))
        self.force_stereo = bool(audio_cfg.get("force_stereo", True))

        model_path = self.config["model"]
        if not os.path.isabs(model_path):
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.abspath(os.path.join(base_dir, model_path))
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Modelo local no encontrado en '{model_path}'. "
                "Descarga previa requerida (offline)."
            )

        # Sólo modo local; no se intenta Hugging Face en offline.
        model_kwargs = {"local_files_only": True}

        print(f"Cargando modelo de emoción (local): {model_path}")
        self.emotion_classifier = pipeline(
            "audio-classification",
            model=model_path,
            model_kwargs=model_kwargs,
        )

    def _extract_features_full(self, y: np.ndarray, sr: int, hop_length: int = 512) -> tuple[np.ndarray, np.ndarray]:
        """Calcula RMS y pitch (pyin) sobre toda la señal."""
        rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
        f0, _, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr,
            hop_length=hop_length,
        )
        return rms, f0

    def process_audio(self, file_path: str, metadata: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        """Procesa audio estéreo (canal objetivo) y devuelve features por ventana.

        Args:
            file_path: Ruta al archivo de audio.
            metadata: Diccionario opcional para futura inyección contextual.
                      TODO(phase2): usar metadata para ajustar umbrales/temas.

        Raises:
            ValueError: Si el audio no es estéreo cuando force_stereo es True.

        Returns:
            DataFrame con tiempo, duración, rms, pitch y emoción por segmento.
        """
        print(f"Processing: {file_path}")

        try:
            y_full, sr = librosa.load(
                file_path,
                sr=self.sample_rate,
                mono=False,
                res_type="kaiser_fast",
            )
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return pd.DataFrame()

        if y_full.ndim < 2:
            if self.force_stereo:
                raise ValueError("Production audio must be stereo split")
            y_target = y_full
        else:
            if self.target_channel >= y_full.shape[0]:
                raise ValueError(f"target_channel={self.target_channel} fuera de rango para el audio.")
            y_target = y_full[self.target_channel, :]

        hop_length_features = 512
        rms_full, f0_full = self._extract_features_full(y_target, sr, hop_length=hop_length_features)

        segments_metadata: List[Dict[str, float]] = []
        audio_batch_16k: List[np.ndarray] = []

        window_size = self.window_seconds
        hop_length_sec = self.stride_seconds
        total_duration = librosa.get_duration(y=y_target, sr=sr)

        max_segments = None if self.max_segments is None else int(self.max_segments)
        seg_count = 0
        start_t = 0.0
        while start_t < total_duration:
            end_t = min(start_t + window_size, total_duration)

            start_sample = int(start_t * sr)
            end_sample = int(end_t * sr)
            y_seg = y_target[start_sample:end_sample]

            # Filtramos silencio para no contaminar calibración ni gastar inferencia.
            if np.mean(np.abs(y_seg)) < 0.005:
                start_t += hop_length_sec
                continue

            if sr != 16000:
                y_seg_16k = librosa.resample(y_seg, orig_sr=sr, target_sr=16000, res_type="kaiser_fast")
            else:
                y_seg_16k = y_seg

            audio_batch_16k.append(y_seg_16k)

            segments_metadata.append(
                {
                    "start": start_t,
                    "end": end_t,
                    "start_sample": start_sample,
                    "end_sample": end_sample,
                }
            )

            seg_count += 1
            if max_segments and seg_count >= max_segments:
                print(f"[warning] Reached max_segments={max_segments}; truncating file windows.")
                break

            start_t += hop_length_sec

        if not segments_metadata:
            return pd.DataFrame()

        try:
            emotion_preds = self._predict_emotions_in_batches(audio_batch_16k)
        except Exception as e:
            print(f"Emotion inference error: {e}")
            emotion_preds = [{"label": "unknown", "score": 0.0}] * len(segments_metadata)

        results: List[Dict[str, Any]] = []

        for i, meta in enumerate(segments_metadata):
            start_frame = int(meta["start_sample"] / hop_length_features)
            end_frame = int(meta["end_sample"] / hop_length_features)

            rms_seg = rms_full[start_frame:end_frame]
            f0_seg = f0_full[start_frame:end_frame]

            rms_mean = float(np.mean(rms_seg)) if len(rms_seg) > 0 else 0.0
            pitch_mean = (
                float(np.nanmean(f0_seg))
                if (len(f0_seg) > 0 and not np.all(np.isnan(f0_seg)))
                else 0.0
            )

            raw_pred = emotion_preds[i]
            emotion_info = raw_pred[0] if isinstance(raw_pred, list) else raw_pred

            results.append(
                {
                    "time": meta["start"],
                    "time_sec": meta["start"],
                    "duration": meta["end"] - meta["start"],
                    "rms": rms_mean,
                    "rms_energy": rms_mean,
                    "pitch": pitch_mean,
                    "pitch_hz": pitch_mean,
                    "emotion": emotion_info["label"],
                    "emotion_label": emotion_info["label"],
                    "score": emotion_info["score"],
                    "emotion_conf": emotion_info["score"],
                }
            )

        return pd.DataFrame(results)

    def _predict_emotions_in_batches(self, audio_batch_16k: List[np.ndarray]) -> List[Any]:
        """Inferencia por lotes pequeños para evitar cuellos de botella."""
        preds: List[Any] = []
        batch_size = self.emotion_batch_size
        for idx in range(0, len(audio_batch_16k), batch_size):
            chunk = audio_batch_16k[idx : idx + batch_size]
            chunk_preds = self.emotion_classifier(chunk, top_k=1)
            preds.extend(chunk_preds)
        return preds

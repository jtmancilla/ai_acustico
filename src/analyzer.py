import os
import librosa
import numpy as np
import pandas as pd
import torch
from transformers import pipeline
from pyannote.audio import Pipeline as PyannotePipeline
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

class AcousticStressAnalyzer:
    def __init__(self):
        """
        Initializes the models.
        Loads ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition.
        """
        print("Loading Emotion Model (Wav2Vec2)...")
        
        # Check for local model first
        model_path = "models/wav2vec2-emotion"
        if not os.path.exists(model_path):
             # Fallback or default to Hub ID if local not found (and internet available)
             model_path = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
             
        self.emotion_classifier = pipeline(
            "audio-classification", 
            model=model_path
        )
        # Placeholder for pyannote pipeline if needed later
        self.diarization_pipeline = None

    def _extract_features_full(self, y, sr, hop_length=512):
        """
        Calculates RMS energy and Pitch (F0) for the entire audio track at once.
        Returns the raw frame-wise feature arrays.
        """
        # 1. RMS Energy (Vectorized)
        rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
        
        # 2. Pitch (F0) (Vectorized / Full Track)
        # pyin on the full track is more stable and efficient than per-segment
        f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), 
                                fmax=librosa.note_to_hz('C7'), 
                                sr=sr, hop_length=hop_length)
        
        return rms, f0

    def process_audio(self, file_path, channel_mode='stereo'):
        """
        Process the audio file.
        :param channel_mode: 'stereo' (split channels, take target) or 'mono' (diarization placeholder).
        :return: DataFrame [time, rms, pitch, emotion, score]
        """
        print(f"Processing: {file_path}")
        
        try:
            # Load audio (preserve channels)
            y_full, sr = librosa.load(file_path, sr=None, mono=False)
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return pd.DataFrame()
        
        # Select target audio
        if channel_mode == 'stereo':
            if y_full.ndim < 2:
                y_target = y_full
            else:
                y_target = y_full[0, :]
        elif channel_mode == 'mono':
            if y_full.ndim > 1:
                y_target = librosa.to_mono(y_full)
            else:
                y_target = y_full
        else:
            return pd.DataFrame() # Unknown mode

        # --- 1. VECTORIZED FEATURE EXTRACTION (Full Audio) ---
        # We compute features once for the whole track to avoid repeated expensive calls
        hop_length_features = 512
        rms_full, f0_full = self._extract_features_full(y_target, sr, hop_length=hop_length_features)
        
        # --- 2. SEGMENTATION & BATCH PREPARATION ---
        segments_metadata = []
        audio_batch_16k = []
        
        window_size = 5 # seconds
        hop_length = 5  # seconds
        total_duration = librosa.get_duration(y=y_target, sr=sr)
        
        for start_t in range(0, int(total_duration), hop_length):
            end_t = min(start_t + window_size, total_duration)
            
            start_sample = int(start_t * sr)
            end_sample = int(end_t * sr)
            y_seg = y_target[start_sample:end_sample]
            
            # Ignore silence
            if np.mean(np.abs(y_seg)) < 0.005:
                continue
                
            # Prepare for Emotion Model (Batching)
            # Resample to 16k immediately
            if sr != 16000:
                y_seg_16k = librosa.resample(y_seg, orig_sr=sr, target_sr=16000)
            else:
                y_seg_16k = y_seg
                
            audio_batch_16k.append(y_seg_16k)
            
            segments_metadata.append({
                'start': start_t,
                'end': end_t,
                'start_sample': start_sample,
                'end_sample': end_sample
            })

        if not segments_metadata:
            return pd.DataFrame()

        # --- 3. BATCH EMOTION PREDICTION ---
        # Pass the list of arrays directly to the pipeline
        try:
            emotion_preds = self.emotion_classifier(audio_batch_16k, top_k=1)
        except Exception as e:
            print(f"Emotion inference error: {e}")
            # Fallback: create dummy predictions
            emotion_preds = [{'label': 'unknown', 'score': 0.0}] * len(segments_metadata)

        # --- 4. ASSEMBLE RESULTS ---
        results = []
        
        for i, meta in enumerate(segments_metadata):
            # Calculate feature indices
            start_frame = int(meta['start_sample'] / hop_length_features)
            end_frame = int(meta['end_sample'] / hop_length_features)
            
            # Slice features (Vectorized access)
            # Handle edge cases where frames might be slightly off due to rounding
            rms_seg = rms_full[start_frame:end_frame]
            f0_seg = f0_full[start_frame:end_frame]
            
            # Aggregate
            rms_mean = np.mean(rms_seg) if len(rms_seg) > 0 else 0.0
            pitch_mean = np.nanmean(f0_seg) if (len(f0_seg) > 0 and not np.all(np.isnan(f0_seg))) else 0.0
            
            emotion_info = emotion_preds[i]
            
            results.append({
                'time': meta['start'],
                'time_sec': meta['start'],
                'duration': meta['end'] - meta['start'],
                'rms': rms_mean,
                'rms_energy': rms_mean,
                'pitch': pitch_mean,
                'pitch_hz': pitch_mean,
                'emotion': emotion_info['label'],
                'emotion_label': emotion_info['label'],
                'score': emotion_info['score'],
                'emotion_conf': emotion_info['score']
            })
            
        return pd.DataFrame(results)

import numpy as np
import pandas as pd

def calculate_stress_index(df):
    """
    Calculates the acoustic stress index based on normalized features and emotion weights.
    Formula: Stress = (Emotion_Weight * 0.5) + (Norm_Pitch * 0.25) + (Norm_RMS * 0.25)
    """
    if df.empty:
        return df

    # Normalize RMS and Pitch (Z-score like behavior against mean)
    # Avoid division by zero
    rms_mean = df['rms_energy'].mean()
    pitch_mean = df['pitch_hz'].replace(0, np.nan).mean()
    
    df['rms_norm'] = df['rms_energy'] / rms_mean if rms_mean > 0 else 0
    df['pitch_norm'] = df['pitch_hz'] / pitch_mean if pitch_mean > 0 else 0
    
    # Emotion Weights: Angry/Fear=1.0, Sad=0.4, Neutral=0.0
    # Extending map for robustness
    emotion_map = {
        'angry': 1.0, 
        'fear': 1.0, 
        'disgust': 0.8, 
        'sad': 0.4, 
        'neutral': 0.0, 
        'happy': -0.2, 
        'surprise': 0.2
    }
    df['emotion_weight'] = df['emotion_label'].map(emotion_map).fillna(0)
    
    # Formula
    df['acoustic_stress_index'] = (df['emotion_weight'] * 0.5) + \
                                  (df['pitch_norm'] * 0.25) + \
                                  (df['rms_norm'] * 0.25)
    
    # Smoothing (Rolling Mean window=3)
    df['stress_trend'] = df['acoustic_stress_index'].rolling(window=3, min_periods=1).mean()
    
    return df

def generate_incident_report(df, threshold=0.8):
    """
    Groups consecutive high-stress frames into single 'Incidents'.
    """
    if df.empty:
        return {"status": "NO_DATA", "incidents": []}
        
    # Filter high stress
    high_stress_df = df[df['stress_trend'] >= threshold].copy()
    
    if high_stress_df.empty:
        return {
            "status": "CLEAN",
            "max_stress": round(df['stress_trend'].max(), 2),
            "incidents": []
        }

    incidents = []
    
    # Logic to group consecutive frames
    # We use a simple gap tolerance of ~5 seconds to merge incidents
    gap_tolerance = 5.0 
    
    current_incident = {
        "start": high_stress_df.iloc[0]['time_sec'],
        "end": high_stress_df.iloc[0]['time_sec'] + high_stress_df.iloc[0]['duration'],
        "peak_stress": high_stress_df.iloc[0]['stress_trend'],
        "emotions": [high_stress_df.iloc[0]['emotion_label']]
    }
    
    last_end = current_incident['end']
    
    for _, row in high_stress_df.iloc[1:].iterrows():
        start = row['time_sec']
        duration = row['duration']
        stress = row['stress_trend']
        emotion = row['emotion_label']
        
        if start <= (last_end + gap_tolerance):
            # Merge
            current_incident['end'] = start + duration
            current_incident['peak_stress'] = max(current_incident['peak_stress'], stress)
            current_incident['emotions'].append(emotion)
            last_end = current_incident['end']
        else:
            # Close current
            emotions = current_incident['emotions']
            current_incident['dominant_emotion'] = max(set(emotions), key=emotions.count)
            del current_incident['emotions']
            incidents.append(current_incident)
            
            # Start new
            current_incident = {
                "start": start,
                "end": start + duration,
                "peak_stress": stress,
                "emotions": [emotion]
            }
            last_end = start + duration
            
    # Append last
    emotions = current_incident['emotions']
    current_incident['dominant_emotion'] = max(set(emotions), key=emotions.count)
    del current_incident['emotions']
    incidents.append(current_incident)
    
    return {
        "status": "CRITICAL",
        "incident_count": len(incidents),
        "incidents": incidents
    }

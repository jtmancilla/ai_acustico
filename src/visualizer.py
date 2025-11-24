import matplotlib.pyplot as plt
import librosa.display
import librosa
import numpy as np

def plot_forensic_analysis(audio_path, df, output_path=None):
    """
    Generates a dual visualization: Mel-Spectrogram vs Stress Index.
    
    :param audio_path: Path to the audio file.
    :param df: DataFrame containing 'time_sec', 'stress_trend', etc.
    :param output_path: If provided, saves the plot to this path.
    """
    
    # 1. Load Audio for Visualization
    y, sr = librosa.load(audio_path, sr=None, mono=True)
        
    # Generate Mel-Spectrogram
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    S_dB = librosa.power_to_db(S, ref=np.max)

    # 2. Configure Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    plt.subplots_adjust(hspace=0.1)

    # --- TOP PLOT: SPECTROGRAM ---
    img = librosa.display.specshow(S_dB, x_axis='time', y_axis='mel', sr=sr, fmax=8000, ax=ax1, cmap='magma')
    ax1.set_title(f'Forensic Spectral Analysis - {audio_path}', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Frequency (Hz)')
    ax1.label_outer()

    # --- BOTTOM PLOT: STRESS TREND ---
    # Plot smoothed trend
    ax2.plot(df['time_sec'], df['stress_trend'], 
             color='#d62728', linewidth=2, label='Stress Index (Smoothed)')
    
    # Threshold line (0.8 as per prompt)
    umbral_stress = 0.8
    ax2.axhline(y=umbral_stress, color='gray', linestyle='--', alpha=0.7, label=f'Threshold ({umbral_stress})')

    # Highlight critical zones
    ax2.fill_between(df['time_sec'], df['stress_trend'], umbral_stress, 
                     where=(df['stress_trend'] >= umbral_stress),
                     interpolate=True, color='red', alpha=0.3, label='Critical Zone')
    
    # Emotion labels
    last_emotion = None
    for idx, row in df.iterrows():
        if row['emotion_label'] in ['angry', 'fear'] and row['emotion_conf'] > 0.6:
            if row['emotion_label'] != last_emotion:
                ax2.annotate(row['emotion_label'].upper(), 
                             (row['time_sec'], row['acoustic_stress_index']),
                             xytext=(0, 10), textcoords='offset points',
                             fontsize=8, color='darkred', fontweight='bold',
                             arrowprops=dict(arrowstyle="->", color='darkred'))
                last_emotion = row['emotion_label']
        else:
            last_emotion = None

    ax2.set_title('Acoustic Stress Index & Emotion Detection', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Stress Index')
    ax2.set_xlabel('Time (s)')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    ax2.set_ylim(bottom=-0.5, top=max(df['stress_trend'].max() + 0.5, 2.0))

    if output_path:
        plt.savefig(output_path)
        plt.close()
    else:
        plt.show()


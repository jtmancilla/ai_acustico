# Acoustic Stress Detector System

## Abstract
The Acoustic Stress Detector System is a modular software pipeline designed to analyze audio recordings from call center environments. Its primary objective is to detect high-stress incidents and user frustration using a hybrid approach that combines classical Signal Processing with modern Deep Learning techniques. Unlike traditional sentiment analysis, this system operates independently of linguistic content (Speech-to-Text), focusing instead on the paralinguistic acoustic characteristics of the voice—specifically loudness, vocal tension, and emotional tone.

## Methodology

The core of the system is the "Acoustic Stress Index," a composite metric derived from three distinct signal vectors analyzed over 5-second non-overlapping windows:

1.  **Physical Intensity (RMS):** Root Mean Square energy analysis to detect volume escalation.
2.  **Vocal Tension (Pitch/F0):** Fundamental frequency analysis using the probabilistic YIN algorithm (pYIN) to detect vocal strain.
3.  **Semantic Emotion (SER):** Deep Learning inference using a fine-tuned Wav2Vec2 Transformer model to classify emotional states (e.g., Anger, Fear).

### Stress Calculation Logic
The raw features are normalized and fused using a weighted linear equation to produce a time-series curve $S(t)$.

**Formula:**
`Stress = (Emotion_Weight * 0.5) + (Normalized_Pitch * 0.25) + (Normalized_RMS * 0.25)`

Where:
*   **Emotion_Weight** is assigned based on the severity of the detected emotion (e.g., Anger=1.0, Sadness=0.4, Neutral=0.0).
*   **Normalized_Pitch** and **Normalized_RMS** are relative to the file's baseline statistics.

## Repository Structure

```text
/
├── Dockerfile                  
├── main.py                     # Entry point for batch processing
├── requirements.txt            
├── src/                        
│   ├── analyzer.py             # Feature extraction & Model inference
│   ├── reporter.py             # Stress calculation & JSON reporting
│   └── visualizer.py           # Spectrograms & Stress Curves
└── notebooks/                 
    ├── 01_concept_onboarding.ipynb    # Introduction to concepts
    └── 02_pipeline_simulation.ipynb   
```

## Installation & Prerequisites

### System Requirements
*   **Python:** Version 3.10 or higher.
*   **System Libraries:** FFmpeg (required for MP3 processing), libsndfile1.
*   **Docker:** Recommended for isolated deployment.

### Local Installation
To install the dependencies locally:

```bash
pip install -r requirements.txt
```

### Docker Build
To build the production container image:

```bash
docker build -t acoustic-stress-detector .
```

## Usage Guide

### Batch Processing (Local)
The system accepts an input directory containing `.mp3` files and an output directory for reports and plots.

```bash
python main.py --input ./data/raw_audio --output ./data/reports
```

### Docker Execution
To run the system in a containerized environment, mount the local directories to the container volumes.

```bash
docker run --rm \
  -v $(pwd)/data/raw_audio:/app/input \
  -v $(pwd)/data/reports:/app/output \
  acoustic-stress-detector \
  python main.py --input /app/input --output /app/output
```

## Resources

The `notebooks/` directory contains executable Python scripts designed for onboarding and testing. These are formatted with standard cell separators (`# %%`) compatible with VS Code and Jupyter Interactive.

*   **`notebooks/01_concept_onboarding.py`**:
    A First Principles guide. It generates synthetic audio signals and manually calculates physical features (RMS, Zero-Crossing Rate) to demonstrate the mathematical basis of the analysis before introducing the AI components.

*   **`notebooks/02_pipeline_simulation.py`**:
    A full system simulation. It generates synthetic analysis data (DataFrames) and passes it through the `reporter` and `visualizer` modules to verify the integration of the pipeline without requiring heavy model loading or external audio files.

## Output Format

### Incident Report (JSON)
The system outputs a JSON file for each processed audio file, detailing detected high-stress incidents.

```json
{
  "file_id": "call_log_001.mp3",
  "status": "CRITICAL",
  "incident_count": 1,
  "global_metrics": {
    "call_duration_sec": 300.5,
    "total_crisis_duration_sec": 15.0,
    "max_stress_observed": 0.95
  },
  "incidents": [
    {
      "start": 120.0,
      "end": 135.0,
      "peak_stress": 0.95,
      "dominant_emotion": "angry"
    }
  ]
}
```

### Forensic Visualization (PNG)
A dual-plot image is generated for every analyzed file:
1.  **Top:** Mel-Spectrogram showing the spectral intensity of the audio.
2.  **Bottom:** The calculated Acoustic Stress Index curve over time, with red highlighting indicating regions where the stress threshold (default 0.8) was exceeded.


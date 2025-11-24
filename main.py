import os
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from src.analyzer import AcousticStressAnalyzer
from src.reporter import calculate_stress_index, generate_incident_report
from src.visualizer import plot_forensic_analysis

def process_single_file(file_path, output_folder):
    try:
        filename = os.path.basename(file_path)
        base_name = os.path.splitext(filename)[0]
        
        # 1. Analyze
        analyzer = AcousticStressAnalyzer()
        df = analyzer.process_audio(file_path, channel_mode='stereo')
        
        if df.empty:
            return f"Skipped (No audio/Empty): {filename}"
            
        # 2. Calculate Stress
        df = calculate_stress_index(df)
        
        # 3. Generate Report
        report = generate_incident_report(df)
        report['file'] = filename
        
        # Save JSON
        json_path = os.path.join(output_folder, f"{base_name}_report.json")
        with open(json_path, 'w') as f:
            json.dump(report, f, indent=2)
            
        # 4. Visualize
        plot_path = os.path.join(output_folder, f"{base_name}_analysis.png")
        plot_forensic_analysis(file_path, df, output_path=plot_path)
        
        return f"Processed: {filename} -> {report['status']}"
        
    except Exception as e:
        return f"Error processing {file_path}: {str(e)}"

def main():
    parser = argparse.ArgumentParser(description="Acoustic Stress Detector Batch Processor")
    parser.add_argument("--input", "-i", required=True, help="Input folder containing MP3 files")
    parser.add_argument("--output", "-o", required=True, help="Output folder for reports")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.output):
        os.makedirs(args.output)
        
    files = [os.path.join(args.input, f) for f in os.listdir(args.input) if f.lower().endswith('.mp3')]
    
    print(f"Found {len(files)} MP3 files in {args.input}")
    
    # Process sequentially for simplicity (or Parallel if needed, but watch out for GPU memory)
    # Using ProcessPoolExecutor as requested in prompt, but limiting workers to avoid OOM with Wav2Vec2
    # Setting max_workers=1 to be safe with heavy models unless on a big machine
    with ProcessPoolExecutor(max_workers=1) as executor:
        futures = [executor.submit(process_single_file, f, args.output) for f in files]
        
        for future in futures:
            print(future.result())

if __name__ == "__main__":
    main()

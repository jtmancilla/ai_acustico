import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from src.analyzer import AcousticStressAnalyzer
from src.config_loader import load_config
from src.reporter import calculate_stress_index, generate_incident_report
from src.visualizer import plot_forensic_analysis


def process_single_file(file_path, output_folder, config):
    try:
        filename = os.path.basename(file_path)
        base_name = os.path.splitext(filename)[0]

        analyzer = AcousticStressAnalyzer(config)
        df = analyzer.process_audio(file_path)

        if df.empty:
            return f"Skipped (No audio/Empty): {filename}"

        df = calculate_stress_index(df, config)
        report = generate_incident_report(df, config)
        report["file"] = filename

        json_path = os.path.join(output_folder, f"{base_name}_report.json")
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2)

        plot_path = os.path.join(output_folder, f"{base_name}_analysis.png")
        plot_forensic_analysis(
            file_path,
            df,
            output_path=plot_path,
            stress_threshold=config["incident"]["stress_threshold"],
            z_limit=config["calibration"]["z_score_threshold"],
            smoothing_window=int(config["incident"].get("smoothing_window", 3)),
            window_seconds=float(config["audio"].get("window_seconds", 0)),
            stride_seconds=float(config["audio"].get("stride_seconds", 0)),
        )

        return f"Processed: {filename} -> {report['status']}"

    except Exception as e:
        return f"Error processing {file_path}: {str(e)}"


def main():
    parser = argparse.ArgumentParser(description="Acoustic Stress Detector Batch Processor")
    parser.add_argument("--input", "-i", required=True, help="Input folder containing MP3 files")
    parser.add_argument("--output", "-o", required=True, help="Output folder for reports")
    parser.add_argument("--config", "-c", default=None, help="Path to YAML config")

    args = parser.parse_args()

    config = load_config(args.config)

    if not os.path.exists(args.output):
        os.makedirs(args.output)

    files = [os.path.join(args.input, f) for f in os.listdir(args.input) if f.lower().endswith(".mp3")]

    print(f"Found {len(files)} MP3 files in {args.input}")

    worker = partial(process_single_file, output_folder=args.output, config=config)
    with ProcessPoolExecutor(max_workers=1) as executor:
        futures = [executor.submit(worker, f) for f in files]
        for future in futures:
            print(future.result())


if __name__ == "__main__":
    main()

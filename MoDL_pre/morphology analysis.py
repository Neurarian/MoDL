import os

from mito_features import run_measurement

# Documented output location for this analysis step
OUTPUT_DIR = os.path.join("..", "final_results", "512x512_pixels")


def measurement(directory_path, output_directory=OUTPUT_DIR):
    return run_measurement(directory_path, output_directory=output_directory)


if __name__ == "__main__":
    upload_path = os.path.join("..", "final_results", "bw")
    measurement(upload_path)

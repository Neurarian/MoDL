import os
import glob
import pandas as pd
import joblib
from PIL import Image

from mito_features import run_measurement

FUNCTION_PREDICTIONS_PATH = os.path.join("..", "final_results", "function_predictions.csv")


def clear_files(folder):
    for root, dirs, files in os.walk(folder):
        for file in files:
            os.remove(os.path.join(root, file))


def crop_image(input_filepath, output_folder, crop_size=512, grid=4):
    original_image = Image.open(input_filepath)
    base_filename = os.path.splitext(os.path.basename(input_filepath))[0]

    for i in range(grid):
        for j in range(grid):
            left, top = j * crop_size, i * crop_size
            right, bottom = left + crop_size, top + crop_size
            cropped_image = original_image.crop((left, top, right, bottom))
            output_filename = f"{base_filename}_{i * grid + j + 1}.png"
            cropped_image.save(os.path.join(output_folder, output_filename))


def process_images_crop(input_folder, output_folder):
    image_formats = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff']
    os.makedirs(output_folder, exist_ok=True)
    for image_format in image_formats:
        for input_filepath in glob.glob(os.path.join(input_folder, image_format)):
            crop_image(input_filepath, output_folder)


def measurement(directory_path):
    return run_measurement(directory_path)


def extract_feature_name(filename):
    return filename.rsplit('_', 1)[0]


def _predict_endpoint(new_samples, model_folder_path, endpoint):
    xgb1 = joblib.load(f'{model_folder_path}/xgb1_{endpoint}.pkl')
    lgb1 = joblib.load(f'{model_folder_path}/lgb1_{endpoint}.pkl')
    xgb2 = joblib.load(f'{model_folder_path}/xgb2_{endpoint}.pkl')

    xgb1_preds = xgb1.predict(new_samples)
    samples_2 = pd.concat([new_samples, pd.DataFrame(xgb1_preds, columns=[f'xgb1_preds_{endpoint}'])], axis=1)

    lgb1_preds = lgb1.predict(samples_2)
    samples_3 = pd.concat([samples_2, pd.DataFrame(lgb1_preds, columns=[f'lgb1_preds_{endpoint}'])], axis=1)

    xgb2_preds = xgb2.predict(samples_3)
    return 0.44 * lgb1_preds + 0.56 * xgb2_preds


def prediction(new_samples_path, model_folder_path):
    new_samples_name = pd.read_csv(new_samples_path)
    identifiers = new_samples_name.iloc[:, 0].apply(extract_feature_name)
    new_samples = new_samples_name.drop(new_samples_name.columns[0], axis=1)

    endpoints = ['MMP', 'ATP', 'mitophagy', 'respiration', 'ROS']
    final_preds = {
        endpoint: _predict_endpoint(new_samples, model_folder_path, endpoint)
        for endpoint in endpoints
    }

    print("Prediction results-")
    results_with_id = pd.DataFrame({
        'image_name': identifiers,
        'Predictions_MMP': final_preds['MMP'],
        'Predictions_ATP': final_preds['ATP'],
        'Predictions_ROS': final_preds['ROS'],
        'Predictions_respiration': final_preds['respiration'],
        'Predictions_mitophagy': final_preds['mitophagy'],
    })
    averaged_results = results_with_id.groupby('image_name').mean().reset_index()

    os.makedirs(os.path.dirname(FUNCTION_PREDICTIONS_PATH), exist_ok=True)
    averaged_results.to_csv(FUNCTION_PREDICTIONS_PATH, index=False)

    print(f"The results have been saved to '{FUNCTION_PREDICTIONS_PATH}'")


if __name__ == "__main__":
    clear_files(os.path.join("..", "final_results", "512x512_pixels"))
    input_folder = os.path.join("..", "final_results", "bw")
    output_folder = os.path.join("..", "final_results", "512x512_pixels")

    process_images_crop(input_folder, output_folder)

    measurement(output_folder)

    model_folder_path = os.path.join("..", "model", "Hela")
    new_samples_path = os.path.join(output_folder, 'Distinct image test.csv')
    prediction(new_samples_path, model_folder_path)

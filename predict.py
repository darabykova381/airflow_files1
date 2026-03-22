import pandas as pd
import joblib
import os
import numpy as np


def predict():
    print("="*50)
    print("Starting Prediction...")
    print("="*50)

    model_path = '/home/daribykov/airflow-ml-project/models/model.pkl'
    test_data_path = '/home/daribykov/airflow-ml-project/data/test/diamonds_new.csv'
    predictions_dir = '/home/daribykov/airflow-ml-project/predictions/'
    predictions_file = os.path.join(predictions_dir, 'predictions.csv')

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return "Prediction failed: Model not found"

    ml_pipeline = joblib.load(model_path)
    print("Model loaded successfully.")

    if not os.path.exists(test_data_path):
        print(
            f"Test data not found at {test_data_path}. Generating sample data.")
        os.makedirs(os.path.dirname(test_data_path), exist_ok=True)

        sample_data = {
            'carat': [0.23, 0.21, 0.23],

            'cut': ['Ideal', 'Premium', 'Good'],
            'color': ['E', 'E', 'E'],

            'clarity': ['SI2', 'SI1', 'VS1'],
            'depth': [61.5, 59.8, 56.9],
            'table': [55.0, 61.0, 65.0],
            'x': [3.95, 3.89, 4.05],
            'y': [3.98, 3.84, 4.07],
            'z': [2.43, 2.31, 2.31]
        }
        df_test = pd.DataFrame(sample_data)
        df_test.to_csv(test_data_path, index=False)
        print("Sample test data generated based on original data structure.")
    else:
        df_test = pd.read_csv(test_data_path)

    for col in df_test.select_dtypes(include=['object']).columns:
        if df_test[col].dtype == 'object' and df_test[col].astype(str).str.startswith("b'").any():
            df_test[col] = df_test[col].str.decode('utf-8').str.strip("'")

    print(f"Test data loaded. Shape: {df_test.shape}")
    print(f"Test data columns: {df_test.columns.tolist()}")

    try:
        predictions = ml_pipeline.predict(df_test)
        df_test['predicted_price'] = predictions
        print("Predictions made successfully.")

        os.makedirs(predictions_dir, exist_ok=True)
        df_test.to_csv(predictions_file, index=False)
        print(f"Predictions saved to {predictions_file}")

        return "Prediction finished successfully"
    except Exception as e:
        print(f"Error during prediction: {str(e)}")

        print("Model type:", type(ml_pipeline))
        if hasattr(ml_pipeline, 'steps'):
            print("Pipeline steps:", ml_pipeline.steps)
        return f"Prediction failed: {str(e)}"


if __name__ == "__main__":
    predict()

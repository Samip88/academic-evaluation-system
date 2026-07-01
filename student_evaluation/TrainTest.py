import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from student_evaluation.RandomForest import RandomForest


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = BASE_DIR / "dataset.csv"
DEFAULT_MODEL_PATH = BASE_DIR / "trained_models" / "Student_Prediction_Model.pkl"
TARGET_MAPPING = {
    "Dropout": 0,
    "Enrolled": 1,
    "Graduate": 2,
}


def accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)


def load_training_data(dataset_path):
    if not dataset_path.exists():
        raise FileNotFoundError(
            "Dataset file not found. Pass --dataset with the CSV path, "
            f"or place the file at '{dataset_path}'."
        )

    df = pd.read_csv(dataset_path)
    df["Target"] = df["Target"].map(TARGET_MAPPING)

    if df["Target"].isna().any():
        raise ValueError("The dataset contains unexpected values in the 'Target' column.")

    y = df["Target"].astype("int64").values
    X = df.drop(columns=["Target"]).values
    return X, y


def main():
    parser = argparse.ArgumentParser(description="Train the student prediction random forest model.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the training CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path where the trained model should be saved.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of the dataset reserved for testing.",
    )
    args = parser.parse_args()

    X, y = load_training_data(args.dataset)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42
    )

    model = RandomForest()
    model.fit(X_train, y_train)

    prediction_test = model.predict(X_test)
    acc = accuracy(y_test, prediction_test)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output)

    print(f"Accuracy: {acc:.4f}")
    print(f"Saved model to: {args.output}")


if __name__ == "__main__":
    main()

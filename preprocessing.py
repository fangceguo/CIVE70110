from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path(__file__).resolve().parent / "data"
TRAIN_START = "2011-01-01"
TEST_START = "2011-03-01"
TEST_END = "2011-04-01"
INTERVAL = pd.Timedelta(seconds=300)
TARGET = "Observations"
INPUT_STEPS = 12
OUTPUT_STEPS = 5


def dataset_name(target, input_seq_len, output_seq_len):
    return f"traffic_data_2011_M1-M2_train_M3_test_{target}_IN{input_seq_len}_OUT{output_seq_len}.npz"


def build_windows(series, input_seq_len, output_seq_len):
    window_len = input_seq_len + output_seq_len
    # A gap starts a new segment so every forecast keeps its five-minute spacing.
    segments = series.index.to_series().diff().ne(INTERVAL).cumsum()
    windows = [
        np.lib.stride_tricks.sliding_window_view(segment.to_numpy(), window_len)
        for _, segment in series.groupby(segments)
        if len(segment) >= window_len
    ]
    if not windows:
        raise ValueError(f"No continuous segment contains {window_len} readings")
    windows = np.concatenate(windows)
    return windows[:, :input_seq_len], windows[:, input_seq_len:]


def load_traffic_series(csv_path, target):
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["CaptureDate"]) + pd.to_timedelta(df["CaptureTime"], unit="s")
    df = df.loc[df["timestamp"].ge(TRAIN_START) & df["timestamp"].lt(TEST_END)]
    series = df.set_index("timestamp")[target].dropna().sort_index()
    if series.index.has_duplicates:
        raise ValueError("Source data contains duplicate timestamps")
    return series


def create_and_save_seq2seq_dataset(file_path, file_name, target, input_seq_len, output_seq_len):
    data_dir = Path(file_path)
    series = load_traffic_series(data_dir / file_name, target)
    train = series.loc[series.index < TEST_START]
    test = series.loc[series.index >= TEST_START]
    train_inputs, train_labels = build_windows(train, input_seq_len, output_seq_len)
    test_inputs, test_labels = build_windows(test, input_seq_len, output_seq_len)

    scaler_inputs = StandardScaler()
    scaler_labels = StandardScaler()
    train_inputs = scaler_inputs.fit_transform(train_inputs)[..., np.newaxis]
    test_inputs = scaler_inputs.transform(test_inputs)[..., np.newaxis]
    train_labels = scaler_labels.fit_transform(train_labels)

    output_path = data_dir / dataset_name(target, input_seq_len, output_seq_len)
    np.savez(
        output_path,
        train_inputs=train_inputs,
        train_labels=train_labels,
        test_inputs=test_inputs,
        test_labels=test_labels[..., np.newaxis],
        means=scaler_labels.mean_,
        stds=scaler_labels.scale_,
    )
    print(f"Data saved as {output_path.name}")
    print(f"Training: {len(train)} readings, {len(train_inputs)} windows")
    print(f"Testing: {len(test)} readings, {len(test_inputs)} windows")


if __name__ == "__main__":
    create_and_save_seq2seq_dataset(DATA_DIR, "raw_data.csv", TARGET, INPUT_STEPS, OUTPUT_STEPS)

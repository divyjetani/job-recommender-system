import pandas as pd
from pathlib import Path
import json
import pickle
import sys
sys.path.append(str(Path(__file__).parent / "Recommender"))
from preprocessor import preprocess_jobs

DATASET_PATH = Path(__file__).parent / "Recommender" / "job_data_2021.ldjson"
PROCESSED_PATH = Path(__file__).parent / "processed_jobs.pkl"

decoder = json.JSONDecoder()
records = []
raw_text = DATASET_PATH.read_text(encoding="utf-8")
index = 0
length = len(raw_text)

while index < length:
    while index < length and raw_text[index].isspace():
        index += 1
    if index >= length:
        break
    record, index = decoder.raw_decode(raw_text, index)
    records.append(record)

jobs_df = pd.DataFrame(records)
processed_df = preprocess_jobs(jobs_df)

with open(PROCESSED_PATH, 'wb') as f:
    pickle.dump(processed_df, f)

print(f"Preprocessed {len(processed_df)} jobs and saved to {PROCESSED_PATH}")

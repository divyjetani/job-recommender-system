# Job Recommender System

This is a hybrid job recommendation engine that combines multiple scoring methods to provide personalized job recommendations.

## Architecture

The system uses a weighted blend of five scoring components:

1. **TF-IDF Content Similarity (40%)** - Matches job descriptions, titles, and skills with user profile
2. **Skill Jaccard Score (30%)** - Measures overlap between user skills and required job skills
3. **Title Keyword Match (15%)** - Matches preferred job titles with job titles
4. **Recency Boost (5%)** - Prioritizes newer job postings (30-day half-life)
5. **User Feedback Signal (10%)** - Boosts recommendations similar to jobs the user has liked

## Files

- `preprocessor.py` - Data cleaning and feature engineering
- `recommender.py` - Core recommendation engine
- `requirements.txt` - Python dependencies

## Usage

### Preprocessing

Run preprocessing once to prepare the data:

```bash
python preprocess.py
```

This loads job data from `job_data_2021.ldjson`, preprocesses it, and saves to `processed_jobs.pkl`.

### Running the API

```bash
python app.py
```

The Flask API provides a `/recommend` endpoint that accepts user profile data and returns job recommendations.

### API Endpoint

**POST /recommend**

Request body:
```json
{
  "skills": ["python", "django"],
  "preferred_titles": ["Backend Developer"],
  "preferred_locs": ["Bangalore, Karnataka, IN"],
  "job_types": ["Full-time"],
  "exp_level": "mid",
  "top_n": 5
}
```

Response: Array of recommended jobs with scores and skill matches.
    "feedback": 0.10,
})
```

---

## Evaluation Metrics

| Metric        | Description                                      |
|---------------|--------------------------------------------------|
| Precision@K   | % of top-K results that are relevant             |
| Recall@K      | % of all relevant jobs found in top-K            |
| NDCG@K        | Ranking quality (rewards relevant results higher)|
| Diversity     | Mean pairwise cosine distance within result list |
| Coverage      | % of catalog recommended to at least one user   |

---

## Extending the System

### Add more skills to the vocabulary

In `preprocessor.py`, extend the `SKILL_VOCAB` list:

```python
SKILL_VOCAB += ["fastapi", "dbt", "airflow", "kafka"]
```

### Tune TF-IDF parameters

```python
rec = JobRecommender(df, tfidf_max_features=20_000, tfidf_ngram_range=(1, 3))
```

### Use collaborative filtering (if you have user interaction data)

1. Build a user-job interaction matrix
2. Use SVD / ALS to produce latent embeddings
3. Blend the CF score into the hybrid as an additional signal

---

## Loading Real Data

Your dataset is in JSONL (one JSON object per line) format:

```python
import pandas as pd, json

# Option 1: JSONL
with open("jobs.jsonl") as f:
    records = [json.loads(line) for line in f]
df = pd.DataFrame(records)

# Option 2: Single JSON array
df = pd.read_json("jobs.json")

# Option 3: CSV
df = pd.read_csv("jobs.csv")
```

Minimum required columns:
`uniq_id`, `job_title`, `job_description`, `company_name`,
`city`, `state`, `country`, `job_type`, `post_date`, `is_remote`

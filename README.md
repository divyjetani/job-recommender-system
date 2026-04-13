# Job Recommender System

This project provides a backend job recommendation API and a frontend interface for requesting recommended jobs.

## Project structure

The main application is organized into two folders.

Root structure:

```
README.md
backend/
  app.py
  preprocess.py
  processed_jobs.pkl
  Recommender/
    job_data_2021.ldjson
    preprocessor.py
    recommender.py
    requirements.txt
frontend/
  package.json
  vite.config.js
  src/
    App.jsx
    main.jsx
    index.css
```

### Backend

- `backend/preprocess.py` - loads the raw JSONL job dataset, cleans text, extracts skills, normalizes locations, computes experience level, and saves the preprocessed job table.

- `backend/processed_jobs.pkl` - preprocessed job data used by the API at startup.

- `backend/app.py` - Flask API server that loads preprocessed jobs, initializes the recommender, and exposes `/recommend`.

- `backend/Recommender/preprocessor.py` - job text cleaning, skill extraction, feature text creation, and job metadata normalization.

- `backend/Recommender/recommender.py` - hybrid recommendation engine that scores jobs and returns ranked results.

- `backend/Recommender/requirements.txt` - Python dependencies required for backend preprocessing and recommendation.

### Frontend

- `frontend/src/App.jsx` - main React UI for submitting user preferences and displaying recommended jobs.

- `frontend/package.json` - frontend dependencies and build scripts.

- `frontend/vite.config.js` - Vite configuration for development.

## How the project works

The workflow is:

1. Preprocess the raw dataset once with `backend/preprocess.py`.

2. This script reads `backend/Recommender/job_data_2021.ldjson`, cleans and normalizes job text, extracts skills from descriptions, computes a usable `feature_text` field, and writes `backend/processed_jobs.pkl`.

3. The Flask backend loads the pickle file at startup and builds a TF-IDF matrix over the job features.

4. The frontend sends profile data to `/recommend` and receives ranked job recommendations.

### Backend flow

- `backend/preprocess.py` handles one-time data preparation.

- `backend/app.py` loads the saved preprocessed jobs and starts the API.

- `backend/Recommender/recommender.py` builds TF-IDF vectors from the `feature_text` field and computes recommendation scores.

## Recommendation algorithm

The recommendation engine uses a weighted hybrid scoring approach.

### Input

The API accepts a JSON payload with fields such as:

- `skills` - list of user skills
- `preferred_titles` - list of job titles or roles the user prefers
- `preferred_locs` - list of preferred locations
- `job_types` - preferred job types
- `exp_level` - target experience level (`junior`, `mid`, or `senior`)
- `liked_job_ids` / `disliked_job_ids` - optional feedback for personalization
- `top_n` - number of results to return
- `diversity_penalty` - optional penalty to discourage multiple results from the same company

### Scoring components

The engine computes five blended scores for each candidate job.

1. **TF-IDF similarity**
   - `feature_text` is generated from job title, category, extracted skills, and cleaned description.
   - The user profile query is built from preferred titles and skills.
   - Cosine similarity is computed between the query vector and each job vector.
   - If the user provides liked jobs, the system also boosts jobs similar to those liked jobs.

2. **Skill overlap**
   - Job skills are extracted from the job description using a vocabulary of technical and role-related terms.
   - The engine computes a Jaccard score between user skills and job skills.

3. **Title match**
   - Preferred title keywords are compared with the job title.
   - The score reflects keyword overlap between requested titles and actual job titles.

4. **Recency boost**
   - Jobs are scored by age using an exponential decay function.
   - Newer postings receive higher recency scores.

5. **Feedback signal**
   - If liked jobs are provided, jobs similar to liked jobs receive a positive boost.
   - Disliked job IDs are excluded from candidate results.

### Final ranking

- All individual components are normalized to the same scale.
- The final job score is a weighted sum of:
  - TF-IDF similarity
  - skill overlap
  - title match
  - recency
  - feedback similarity
- Candidate jobs are filtered by location, job type, and experience level before ranking.
- The top ranked jobs are returned.

## Running the project

### Backend setup

1. Create a Python environment.
2. Install backend dependencies from `backend/Recommender/requirements.txt`.
3. Run one-time preprocessing:

```bash
cd backend
python preprocess.py
```

4. Run the Flask API:

```bash
python app.py
```

### Frontend setup

1. Install frontend dependencies:

```bash
cd frontend
npm install
```

2. Run the frontend development server:

```bash
npm run dev
```

## API usage

Send a POST request to `/recommend` with JSON profile data.

Example request body:

```json
{
  "skills": ["python", "machine learning"],
  "preferred_titles": ["data scientist"],
  "preferred_locs": ["Bangalore"],
  "job_types": ["Full-time"],
  "exp_level": "mid",
  "top_n": 5
}
```

The response is a list of job records with recommended score fields and matched skills.

## Notes

- The backend relies on `backend/processed_jobs.pkl` at runtime, so preprocessing must complete before starting `backend/app.py`.
- The frontend is a React application that consumes the backend API.
- Only the files and folders listed above are part of the current application workflow.

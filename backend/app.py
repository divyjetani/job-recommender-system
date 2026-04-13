from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
from pathlib import Path
import pickle
import sys
sys.path.append(str(Path(__file__).parent / "Recommender"))
from recommender import JobRecommender, UserProfile

app = Flask(__name__)
CORS(app)

PROCESSED_PATH = Path(__file__).parent / "processed_jobs.pkl"

with open(PROCESSED_PATH, 'rb') as f:
    jobs_df = pickle.load(f)

print(f"Loaded {len(jobs_df)} preprocessed jobs")

recommender = JobRecommender(jobs_df)
recommender.fit()
print("Recommender ready")

@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.get_json()
    user_profile = UserProfile(
        skills=data.get('skills', []),
        preferred_titles=data.get('preferred_titles', []),
        preferred_locs=data.get('preferred_locs', []),
        job_types=data.get('job_types', []),
        exp_level=data.get('exp_level'),
        liked_job_ids=data.get('liked_job_ids', []),
        disliked_job_ids=data.get('disliked_job_ids', [])
    )
    top_n = data.get('top_n', 5)
    diversity_penalty = data.get('diversity_penalty', 0.0)
    try:
        recommendations = recommender.recommend(user_profile, top_n=top_n, diversity_penalty=diversity_penalty)
        result = recommendations.to_dict('records')
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)

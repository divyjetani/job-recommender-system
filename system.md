# Job Recommendation System — Hybrid (Content + Collaborative)

This project is a full-stack **job recommender system** that uses both **content-based filtering** (via TF-IDF and job descriptions) and **collaborative filtering** (via user-job interaction matrix and KNN). It includes a Flask API backend and a React frontend with live filter options.

---

## 🗂️ Project Structure

```
job-recommender/
├── backend/
│   ├── app.py               # Flask API
│   ├── recommender.py       # Recommender logic
│   ├── users.csv            # User profiles
│   ├── jobs.csv             # Job listings
│   └── interactions.csv     # User-job interactions
├── frontend/
│   └── JobRecommender.jsx   # React frontend page
```

---

## 📌 Features

* TF-IDF-based content recommender (skills, roles, job descriptions)
* Collaborative filtering using KNN on implicit feedback (apply, save, view)
* Hybrid recommender (weighted content + collaborative + salary/location)
* REST API endpoint (`POST /recommend`)
* Frontend UI with form inputs and filter options (location, job type, experience)
* CORS-enabled backend for cross-origin frontend requests

---

## ⚙️ Backend Setup (Flask)

### 1. Install requirements

```bash
pip install flask flask-cors pandas scikit-learn
```

### 2. Run the Flask API

```bash
cd backend
python app.py
```

By default, it runs on `http://localhost:5000`

---

## 🔌 API Usage

### Endpoint:

```
POST /recommend
```

### Request Body:

```json
{
  "user_id": "U003",
  "top_n": 5,
  "filters": {
    "location": "Delhi",
    "job_type": "Remote",
    "min_exp": 1,
    "max_exp": 5
  }
}
```

### Response:

JSON array of job recommendations with fields like:

```json
[
  {
    "job_title": "Full Stack Developer",
    "company": "StartupX",
    "location": "Delhi",
    "job_type": "Remote",
    "min_experience": 1,
    "max_experience": 4,
    "salary": 1000000,
    "score": 0.81
  },
  ...
]
```

---

## 🌐 Frontend Setup (React)

### 1. Create React App

```bash
npm create vite@latest frontend --template react
cd frontend
npm install
```

### 2. Add Tailwind (optional for styles)

Follow: [https://tailwindcss.com/docs/guides/vite](https://tailwindcss.com/docs/guides/vite)

### 3. Replace `App.jsx` or use `JobRecommender.jsx`

Paste the provided UI from `JobRecommender.jsx` into your page.

### 4. Run React

```bash
npm run dev
```

Open `http://localhost:5173`

---

## 🔐 CORS Fix

To allow frontend → backend communication:

In `app.py`:

```python
from flask_cors import CORS
CORS(app)  # Enables CORS for all origins
```

Install with:

```bash
pip install flask-cors
```

---

## 📊 Sample Data Format

### users.csv

```
user_id,age,education,experience_years,skills,preferred_location,preferred_role,expected_salary
U001,22,B.Tech,0,"Python,SQL,ML",Bangalore,Data Scientist,600000
...
```

### jobs.csv

```
job_id,company,job_title,required_skills,location,min_experience,max_experience,salary,job_type
J001,Infosys,Data Analyst,"Python,SQL,Excel",Bangalore,0,2,550000,Full-time
...
```

### interactions.csv

```
user_id,job_id,interaction,rating
U001,J001,apply,5
U001,J004,view,3
...
```

---

## 🧪 Future Ideas

* Resume upload + auto skill parsing
* Real-time feedback scoring
* ChatGPT resume matcher
* Multi-language support

---

## 👨‍💻 Author & Acknowledgments

Built using Python, Flask, Scikit-learn, React, and Tailwind. Data adapted from synthetic or publicly shared job datasets.

MIT License © 2026

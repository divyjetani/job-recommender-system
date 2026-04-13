import re
import string
import pandas as pd
import numpy as np
from html.parser import HTMLParser
from typing import List, Optional

class _HTMLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.reset()
        self.fed = []

    def handle_data(self, d):
        self.fed.append(d)

    def get_data(self):
        return " ".join(self.fed)

def strip_html(html: str) -> str:
    s = _HTMLStripper()
    s.feed(html or "")
    return s.get_data()

SKILL_VOCAB: List[str] = [
    "python", "ruby", "java", "javascript", "typescript", "golang", "rust",
    "c++", "c#", "scala", "kotlin", "swift", "php", "r", "matlab",
    "ruby on rails", "rails", "django", "flask", "fastapi", "spring",
    "react", "angular", "vue", "next.js", "nuxt", "express", "node.js",
    "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch",
    "lucene", "solr", "cassandra", "dynamodb", "sqlite",
    "aws", "gcp", "azure", "docker", "kubernetes", "ci/cd", "jenkins",
    "terraform", "ansible", "linux",
    "machine learning", "deep learning", "nlp", "tensorflow", "pytorch",
    "scikit-learn", "pandas", "spark", "hadoop",
    "rest api", "graphql", "microservices", "tdd", "agile", "scrum",
    "mvc", "oop", "git",
]

SKILL_VOCAB_SORTED = sorted(SKILL_VOCAB, key=len, reverse=True)

def extract_skills(text: str) -> List[str]:
    text_lower = text.lower()
    found = set()
    for skill in SKILL_VOCAB_SORTED:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text_lower):
            found.add(skill)
    return sorted(found)

def clean_text(text: str) -> str:
    text = strip_html(text or "")
    text = text.lower()
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess_jobs(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.drop_duplicates(subset="uniq_id", inplace=True)
    df.reset_index(drop=True, inplace=True)
    for col in ["job_title", "category", "company_name", "city",
                "state", "country", "job_description", "job_type"]:
        df[col] = df[col].fillna("").astype(str)
    df["clean_description"] = df["job_description"].apply(clean_text)
    df["skills"] = df["clean_description"].apply(extract_skills)
    df["skills_str"] = df["skills"].apply(lambda s: " ".join(s))
    df["feature_text"] = (
        df["job_title"].str.lower() + " " +
        df["job_title"].str.lower() + " " +
        df["category"].str.lower() + " " +
        df["skills_str"] + " " + df["skills_str"] +
        df["clean_description"]
    )
    df["is_remote"] = df["is_remote"].astype(str).str.lower().map(
        {"true": True, "1": True, "yes": True}
    ).fillna(False)
    df["location"] = (
        df["city"].str.strip() + ", " +
        df["state"].str.strip() + ", " +
        df["country"].str.strip()
    ).str.strip(", ")
    df["post_date"] = pd.to_datetime(df["post_date"], errors="coerce")
    def _exp_level(text: str) -> str:
        t = text.lower()
        if any(x in t for x in ["senior", "sr.", "lead", "principal", "staff", "10+ years", "8+ years"]):
            return "senior"
        if any(x in t for x in ["junior", "jr.", "entry", "fresher", "0-1", "0-2"]):
            return "junior"
        return "mid"
    df["exp_level"] = df["job_description"].apply(_exp_level)
    return df

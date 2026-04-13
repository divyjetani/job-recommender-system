from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

from preprocessor import preprocess_jobs, extract_skills

warnings.filterwarnings("ignore")

@dataclass
class UserProfile:
    skills: List[str] = field(default_factory=list)
    preferred_titles: List[str] = field(default_factory=list)
    preferred_locs: List[str] = field(default_factory=list)
    job_types: List[str] = field(default_factory=list)
    exp_level: Optional[str] = None
    liked_job_ids: List[str] = field(default_factory=list)
    disliked_job_ids: List[str] = field(default_factory=list)

    @property
    def skills_set(self) -> set:
        return {s.lower() for s in self.skills}

    def add_liked(self, job_id: str):
        if job_id not in self.liked_job_ids:
            self.liked_job_ids.append(job_id)

    def add_disliked(self, job_id: str):
        if job_id not in self.disliked_job_ids:
            self.disliked_job_ids.append(job_id)

class JobRecommender:
    DEFAULT_WEIGHTS = {
        "tfidf":   0.40,
        "skill":   0.30,
        "title":   0.15,
        "recency": 0.05,
        "feedback":0.10,
    }

    def __init__(
        self,
        jobs_df: pd.DataFrame,
        weights: Optional[Dict[str, float]] = None,
        tfidf_max_features: int = 15_000,
        tfidf_ngram_range: Tuple[int, int] = (1, 2),
    ):
        self.raw_df = jobs_df
        self.weights = weights or self.DEFAULT_WEIGHTS
        self._tfidf_max_features = tfidf_max_features
        self._tfidf_ngram_range = tfidf_ngram_range

        self.df: pd.DataFrame = pd.DataFrame()
        self.tfidf_matrix = None
        self.vectorizer: Optional[TfidfVectorizer] = None
        self._fitted = False

    def fit(self) -> "JobRecommender":
        if "feature_text" not in self.raw_df.columns:
            print("⚙  Preprocessing jobs …")
            self.df = preprocess_jobs(self.raw_df)
            print(f"   → {len(self.df)} jobs after deduplication")
        else:
            print("⚙  Using preprocessed jobs …")
            self.df = self.raw_df
            print(f"   → {len(self.df)} preprocessed jobs")

        print("⚙  Building TF-IDF matrix …")
        self.vectorizer = TfidfVectorizer(
            max_features=self._tfidf_max_features,
            ngram_range=self._tfidf_ngram_range,
            sublinear_tf=True,
            stop_words="english",
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["feature_text"])
        print(f"   → TF-IDF shape: {self.tfidf_matrix.shape}")

        self._fitted = True
        return self

    def _apply_hard_filters(
        self,
        profile: UserProfile,
        candidate_df: pd.DataFrame,
    ) -> pd.DataFrame:
        df = candidate_df.copy()
        exclude = set(profile.liked_job_ids) | set(profile.disliked_job_ids)
        df = df[~df["uniq_id"].isin(exclude)]
        if profile.job_types:
            types_lower = {t.lower() for t in profile.job_types}
            mask = df["job_type"].str.lower().isin(types_lower) | df["job_type"].eq("")
            df = df[mask]
        if profile.exp_level:
            df = df[
                (df["exp_level"] == profile.exp_level) |
                (df["exp_level"] == "mid")
            ]
        if profile.preferred_locs:
            locs_lower = {loc.lower() for loc in profile.preferred_locs}

            def _loc_match(row):
                if row["is_remote"]:
                    return True
                loc = row["location"].lower()
                return any(pref in loc for pref in locs_lower)

            df = df[df.apply(_loc_match, axis=1)]

        return df

    def _tfidf_scores(
        self,
        profile: UserProfile,
        candidate_indices: np.ndarray,
    ) -> np.ndarray:
        query_parts = (
            list(profile.preferred_titles) * 2 +
            list(profile.skills) * 2
        )
        query_text = " ".join(query_parts).lower()
        query_vec = self.vectorizer.transform([query_text])
        cand_matrix = self.tfidf_matrix[candidate_indices]
        scores = cosine_similarity(query_vec, cand_matrix).flatten()
        if profile.liked_job_ids:
            liked_idx = self.df[
                self.df["uniq_id"].isin(profile.liked_job_ids)
            ].index.tolist()
            if liked_idx:
                liked_matrix = self.tfidf_matrix[liked_idx]
                liked_scores = cosine_similarity(liked_matrix, cand_matrix).mean(axis=0)
                scores = 0.7 * scores + 0.3 * liked_scores

        return scores

    def _skill_scores(
        self,
        profile: UserProfile,
        candidate_df: pd.DataFrame,
    ) -> np.ndarray:
        user_skills = profile.skills_set
        if not user_skills:
            return np.zeros(len(candidate_df))

        def _jaccard(job_skills):
            job_set = set(job_skills)
            if not job_set:
                return 0.0
            return len(user_skills & job_set) / len(user_skills | job_set)

        return candidate_df["skills"].apply(_jaccard).values

    def _title_scores(
        self,
        profile: UserProfile,
        candidate_df: pd.DataFrame,
    ) -> np.ndarray:
        if not profile.preferred_titles:
            return np.zeros(len(candidate_df))

        keywords = {kw.lower() for title in profile.preferred_titles
                    for kw in title.split()}

        def _match(title: str) -> float:
            title_words = set(title.lower().split())
            overlap = keywords & title_words
            return len(overlap) / max(len(keywords), 1)

        return candidate_df["job_title"].apply(_match).values

    def _recency_scores(self, candidate_df: pd.DataFrame) -> np.ndarray:
        now = pd.Timestamp.now()
        days_old = (now - candidate_df["post_date"]).dt.days.fillna(365).clip(lower=0)
        return np.exp(-days_old.values / 30)

    def recommend(
        self,
        profile: UserProfile,
        top_n: int = 10,
        diversity_penalty: float = 0.0,
    ) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call .fit() before .recommend()")

        # ── Hard filters ─────────────────────────────────────────────────
        candidates = self._apply_hard_filters(profile, self.df)
        if candidates.empty:
            print("⚠  No candidates after filtering. Relaxing filters …")
            candidates = self.df[~self.df["uniq_id"].isin(profile.disliked_job_ids)]

        cand_indices = candidates.index.values

        # ── Individual scores ─────────────────────────────────────────────
        s_tfidf   = self._tfidf_scores(profile, cand_indices)
        s_skill   = self._skill_scores(profile, candidates)
        s_title   = self._title_scores(profile, candidates)
        s_recency = self._recency_scores(candidates)

        # Feedback signal: liked jobs boost nearby; disliked penalise
        s_feedback = np.zeros(len(candidates))
        if profile.liked_job_ids:
            liked_idx = self.df[
                self.df["uniq_id"].isin(profile.liked_job_ids)
            ].index.tolist()
            if liked_idx:
                liked_mat = self.tfidf_matrix[liked_idx]
                cand_mat  = self.tfidf_matrix[cand_indices]
                s_feedback = cosine_similarity(liked_mat, cand_mat).mean(axis=0)

        # ── Normalise all scores to [0, 1] ────────────────────────────────
        def _norm(arr: np.ndarray) -> np.ndarray:
            mn, mx = arr.min(), arr.max()
            return (arr - mn) / (mx - mn + 1e-9)

        s_tfidf   = _norm(s_tfidf)
        s_skill   = _norm(s_skill)
        s_title   = _norm(s_title)
        s_recency = _norm(s_recency)
        s_feedback= _norm(s_feedback)

        # ── Weighted blend ────────────────────────────────────────────────
        w = self.weights
        final_score = (
            w["tfidf"]    * s_tfidf   +
            w["skill"]    * s_skill   +
            w["title"]    * s_title   +
            w["recency"]  * s_recency +
            w["feedback"] * s_feedback
        )

        # ── Diversity penalty (same company) ─────────────────────────────
        if diversity_penalty > 0:
            final_score = self._apply_diversity(
                final_score, candidates, diversity_penalty
            )

        # ── Assemble result ───────────────────────────────────────────────
        result = candidates.copy().reset_index(drop=True)
        result["score"]          = final_score
        result["score_tfidf"]    = s_tfidf
        result["score_skill"]    = s_skill
        result["score_title"]    = s_title
        result["score_recency"]  = s_recency
        result["score_feedback"] = s_feedback
        result["skill_match"]    = result["skills"].apply(
            lambda job_skills: sorted(profile.skills_set & set(job_skills))
        )
        result["skill_match_pct"] = result["skill_match"].apply(len) / max(len(profile.skills_set), 1) * 100

        return (
            result
            .sort_values("score", ascending=False)
            .head(top_n)
            [["uniq_id", "job_title", "company_name", "location", "job_type",
              "exp_level", "skills", "skill_match", "skill_match_pct",
              "post_date", "score", "score_tfidf", "score_skill",
              "score_title", "score_recency", "score_feedback", "is_remote"]]
            .reset_index(drop=True)
        )

    # ── Diversity helper ──────────────────────────────────────────────────

    @staticmethod
    def _apply_diversity(
        scores: np.ndarray,
        candidates: pd.DataFrame,
        penalty: float,
    ) -> np.ndarray:
        """
        Greedy max-marginal-relevance style diversity:
        after the first result from a company, subsequent results
        from the same company are penalised.
        """
        order = np.argsort(scores)[::-1]
        seen_companies: Dict[str, int] = {}
        adjusted = scores.copy()
        for rank, idx in enumerate(order):
            company = candidates.iloc[idx]["company_name"].lower()
            count = seen_companies.get(company, 0)
            if count > 0:
                adjusted[idx] *= max(0.0, 1.0 - penalty * count)
            seen_companies[company] = count + 1
        return adjusted

    # ── Similar job lookup ────────────────────────────────────────────────

    def similar_to_job(self, job_id: str, top_n: int = 10) -> pd.DataFrame:
        """Find jobs similar to a given job ID (item-to-item)."""
        if not self._fitted:
            raise RuntimeError("Call .fit() first")

        row = self.df[self.df["uniq_id"] == job_id]
        if row.empty:
            raise ValueError(f"Job ID '{job_id}' not found")

        idx = row.index[0]
        job_vec = self.tfidf_matrix[idx]
        sims = cosine_similarity(job_vec, self.tfidf_matrix).flatten()
        sims[idx] = -1  # exclude self

        top_idx = np.argsort(sims)[::-1][:top_n]
        result = self.df.iloc[top_idx].copy()
        result["similarity"] = sims[top_idx]
        return result[["uniq_id", "job_title", "company_name",
                        "location", "skills", "similarity"]].reset_index(drop=True)

    def explain(self, profile: UserProfile, job_id: str) -> Dict:
        row = self.df[self.df["uniq_id"] == job_id]
        if row.empty:
            return {"error": "Job not found"}

        job = row.iloc[0]
        matched_skills = profile.skills_set & set(job["skills"])
        missing_skills = set(job["skills"]) - profile.skills_set

        return {
            "job_title":      job["job_title"],
            "company":        job["company_name"],
            "matched_skills": sorted(matched_skills),
            "missing_skills": sorted(missing_skills),
            "skill_coverage": f"{len(matched_skills)}/{len(job['skills'])} skills matched",
            "is_remote":      job["is_remote"],
            "exp_level":      job["exp_level"],
            "posted":         str(job["post_date"])[:10],
        }

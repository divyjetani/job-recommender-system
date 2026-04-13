import React, { useState } from "react";

export default function App() {
  const [skills, setSkills] = useState("");
  const [preferredTitles, setPreferredTitles] = useState("");
  const [preferredLocs, setPreferredLocs] = useState("");
  const [jobTypes, setJobTypes] = useState("");
  const [expLevel, setExpLevel] = useState("");
  const [topN, setTopN] = useState(5);
  const [jobs, setJobs] = useState([]);
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);

    // Parse comma-separated values into arrays
    const skillsArray = skills.split(',').map(s => s.trim()).filter(s => s);
    const titlesArray = preferredTitles.split(',').map(t => t.trim()).filter(t => t);
    const locsArray = preferredLocs.split(',').map(l => l.trim()).filter(l => l);
    const typesArray = jobTypes.split(',').map(t => t.trim()).filter(t => t);

    try {
      const res = await fetch("http://localhost:5000/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          skills: skillsArray,
          preferred_titles: titlesArray,
          preferred_locs: locsArray,
          job_types: typesArray,
          exp_level: expLevel || null,
          top_n: parseInt(topN),
        }),
      });
      const data = await res.json();
      setJobs(data);
      // go to #results
      document.getElementById("results")?.scrollIntoView({ behavior: "smooth" });
    } catch (err) {
      console.error("Error fetching jobs:", err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="p-6 max-w-3xl mx-auto">
      <div className="bg-cyan-50 p-6 rounded-lg shadow-lg shadow-blue-200 border border-cyan-300">
        <h1 className="text-2xl font-bold mb-6 text-center">Job Recommender</h1><hr className="text-cyan-600"/>

        <form
          onSubmit={handleSubmit}
          className="grid grid-cols-2 gap-4 p-2 mt-2"
        >
          <div>
            <label>Skills (comma-separated):</label>
            <input
              value={skills}
              onChange={(e) => setSkills(e.target.value)}
              className="w-full border rounded p-2"
              placeholder="e.g., python, django, react"
              required
            />
          </div>

          <div>
            <label>Preferred Job Titles (comma-separated):</label>
            <input
              value={preferredTitles}
              onChange={(e) => setPreferredTitles(e.target.value)}
              className="w-full border rounded p-2"
              placeholder="e.g., Backend Developer, Python Engineer"
            />
          </div>

          <div>
            <label>Preferred Locations (comma-separated):</label>
            <input
              value={preferredLocs}
              onChange={(e) => setPreferredLocs(e.target.value)}
              className="w-full border rounded p-2"
              placeholder="e.g., Bangalore, Karnataka, IN"
            />
          </div>

          <div>
            <label>Job Types (comma-separated):</label>
            <input
              value={jobTypes}
              onChange={(e) => setJobTypes(e.target.value)}
              className="w-full border rounded p-2"
              placeholder="e.g., Full-time, Remote"
            />
          </div>

          <div>
            <label>Experience Level:</label>
            <select
              value={expLevel}
              onChange={(e) => setExpLevel(e.target.value)}
              className="w-full border rounded p-2"
            >
              <option value="">Any</option>
              <option value="junior">Junior</option>
              <option value="mid">Mid</option>
              <option value="senior">Senior</option>
            </select>
          </div>

          <div>
            <label>Number of Recommendations:</label>
            <input
              type="number"
              value={topN}
              onChange={(e) => setTopN(e.target.value)}
              className="w-full border rounded p-2"
              min="1"
              max="20"
            />
          </div>

          <div className="col-span-2 text-center">
            <button type="submit" className="btn-my">
              {loading ? "Loading..." : "Recommend Jobs"}
            </button>
          </div>
        </form>
      </div>

      <div className="mt-6 bg-cyan-50 p-6 rounded-lg shadow-lg shadow-blue-200 border border-cyan-300" id="results">
        {jobs.length > 0 && (
          <>
            <h2 className="text-xl font-semibold text-center mb-4">Top Jobs</h2><hr className="text-cyan-600"/>
            <table className="w-full text-sm border mt-4">
              <thead className="bg-cyan-200">
                <tr>
                  <th className="border px-2 py-1">Title</th>
                  <th className="border px-2 py-1">Company</th>
                  <th className="border px-2 py-1">Location</th>
                  <th className="border px-2 py-1">Type</th>
                  <th className="border px-2 py-1">Experience</th>
                  <th className="border px-2 py-1">Skill Match</th>
                  <th className="border px-2 py-1">Score</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((job, idx) => (
                  <tr key={idx} className="border-t">
                    <td className="border px-2 py-1">{job.job_title}</td>
                    <td className="border px-2 py-1">{job.company_name}</td>
                    <td className="border px-2 py-1">{job.location}</td>
                    <td className="border px-2 py-1">{job.job_type}</td>
                    <td className="border px-2 py-1">{job.exp_level}</td>
                    <td className="border px-2 py-1">{job.skill_match_pct?.toFixed(1)}%</td>
                    <td className="border px-2 py-1">{job.score?.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </div>
    </div>
  );
}

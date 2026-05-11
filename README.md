# Resume Matching Engine
**Redrob AI Campus Hackathon — Individual Submission**

A skill-based resume ranking system built from scratch using only Python's standard library. Given 10 candidate resumes and 3 job descriptions, it normalizes noisy skill data, computes TF-IDF vectors, and ranks candidates per JD using cosine similarity.

---

## How it works

```
Raw Resume Skills
      │
      ▼
  Normalize          → lowercase, split by comma, alias map, discard unknowns
      │
      ▼
  Deduplicate        → each canonical skill appears once per resume
      │
      ▼
  Build Vocabulary   → sorted alphabetically from all resume skills
      │
      ▼
  TF-IDF Vectors     → TF = 1/N,  IDF = ln(10 / df)
      │
      ▼
  JD Binary Vectors  → 1 if skill in JD, 0 otherwise (same vocabulary)
      │
      ▼
  Cosine Similarity  → dot(resume, JD) / (|resume| × |JD|)
      │
      ▼
  Top 3 per JD       → ranked by score, ties broken alphabetically
```

---

## Formulas used

| Term | Formula |
|------|---------|
| TF | `1 / N` — where N = total unique skills in resume |
| IDF | `ln(10 / df)` — natural log, no smoothing |
| TF-IDF | `TF × IDF` |
| Cosine | `(A · B) / (‖A‖ × ‖B‖)` |

---

## Results

**JD-1 — Kakao (ML Engineer)**
`Sneha Patel(0.57), Karan Mehta(0.53), Arjun Sharma(0.40)`

**JD-2 — Naver (Backend Engineer)**
`Rahul Gupta(0.81), Ananya Krishnan(0.28), Deepika Rao(0.19)`

**JD-3 — Line (Frontend Engineer)**
`Aditya Kumar(0.67), Priya Nair(0.58), Ananya Krishnan(0.35)`

---

## Run it

```bash
python resume_matching.py
```

No dependencies. Python 3.6+ only.

---

## Project structure

```
redrob-resume-engine/
├── resume_matching.py   # complete solution
├── walkthrough.md       # step-by-step logic explanation
└── README.md
```

---

## Constraints followed

- No external libraries (no numpy, pandas, scikit-learn)
- SKILL_ALIASES used exactly as provided — not modified
- Vocabulary built from resume skills only
- TF-IDF computed only for resumes, not JDs
- Multi-word phrases matched before single tokens

# Step-by-step walkthrough

This document explains the logic behind each stage of the solution.

---

## Step 1 — Skill normalization

The raw resume data has a bunch of issues — typos like `Pyhton`, `JavaScrpit`, `kubernates`, mixed casing, and inconsistent formatting like `Node.JS` vs `nodejs`. The normalize function handles all of this.

First, the raw string is split by comma and every token is lowercased. Then we try to match each token against the SKILL_ALIASES map. The important thing here is that we sort the alias keys by length (longest first) before matching, so multi-word phrases like `"spring boot"` and `"feature engineering"` get picked up before their individual words would be processed. Anything that doesn't match any alias key gets silently dropped.

Example:
```
Input : "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"
Output: ['python', 'machine_learning', 'sql', 'pandas', 'numpy', 'deep_learning']
```

---

## Step 2 — Deduplication

Since we're treating each resume as a bag of skills and TF is defined as `1/N`, a skill can only appear once. After normalization, we track a `seen` set and skip any canonical skill we've already added. In practice for this dataset, the raw data doesn't have many exact duplicates — but some resumes map two different raw tokens to the same canonical skill (e.g. `matplotlib` and `data-viz` both become `data_visualization`), so this step actually matters.

---

## Step 3 — Vocabulary construction

We take the union of all normalized, deduplicated skill sets across all 10 resumes and sort alphabetically. This gives us 48 unique canonical skills.

The vocabulary is built from resume skills only — JD skills that don't appear in any resume are simply ignored (they'd contribute nothing to cosine similarity anyway since all resume vectors would have 0 there).

---

## Step 4 — TF-IDF vectors

For each resume, we compute a 48-dimensional vector.

**TF:** Since every skill appears exactly once after deduplication, TF is simply `1 / N` where N is the number of unique skills in that resume. A resume with 6 skills has TF = 0.1667 for each of its skills.

**IDF:** `ln(10 / df)` where df is how many of the 10 resumes contain that skill. A skill like `python` appears in 6 resumes → IDF = ln(10/6) ≈ 0.511. A rare skill like `bert` appears in only 1 resume → IDF = ln(10/1) ≈ 2.303. This is what makes rare, specific skills matter more.

**TF-IDF:** Just `TF × IDF`. High value = rare skill that this candidate has.

---

## Step 5 — JD binary vectors

JD skills go through the same normalization pipeline (lowercase, alias map, drop unknowns). The result is a binary vector over the same 48-term vocabulary — 1 if the JD requires that skill, 0 otherwise. No TF-IDF for JDs as per the problem spec.

---

## Step 6 — Cosine similarity and ranking

Cosine similarity measures the angle between two vectors — it doesn't care about vector length, only direction. This is ideal here because a longer resume shouldn't automatically score higher.

```
cosine(resume, JD) = dot_product / (||resume|| × ||JD||)
```

For each JD, we compute cosine similarity with all 10 resumes, sort by score descending, and take the top 3. Ties are broken alphabetically by candidate name.

---

## Why these candidates ranked highest

**JD-1 (ML Engineer):** Sneha Patel wins because she has `tensorflow`, `keras`, `nlp`, `bert`, and `data_visualization` — all rare skills with high IDF. Karan Mehta is second with `machine_learning`, `xgboost`, `feature_engineering`, `sql`, `data_visualization`.

**JD-2 (Backend Engineer):** Rahul Gupta dominates with a 0.81 score — he has `java`, `spring_boot`, `mysql`, `microservices`, `docker`, `kubernetes`, all of which have high IDF (df=1 or df=2).

**JD-3 (Frontend Engineer):** Aditya Kumar leads with `react`, `typescript`, `graphql`, `redux`, `nodejs`, `jest` — 6 relevant skills, many with IDF > 1.6.

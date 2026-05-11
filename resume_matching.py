import math

# ─────────────────────────────────────────────
#  SKILL ALIASES  (provided by problem sheet)
# ─────────────────────────────────────────────
SKILL_ALIASES = {
    "python": "python", "pyhton": "python",
    "java": "java",
    "javascript": "javascript", "javascrpit": "javascript", "js": "javascript",
    "typescript": "typescript", "typescrpit": "typescript",
    "c++": "cpp", "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",
    "machinelearning": "machine_learning", "machine learning": "machine_learning",
    "ml": "machine_learning", "sklearn": "machine_learning",
    "deeplearning": "deep_learning", "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow", "pytorch": "pytorch", "keras": "keras",
    "nlp": "nlp", "bert": "bert", "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics", "stats": "statistics",
    "regression": "regression", "clustering": "clustering",
    "data-viz": "data_visualization", "data visualization": "data_visualization",
    "data viz": "data_visualization", "matplotlib": "data_visualization",
    "tableau": "data_visualization", "power-bi": "data_visualization",
    "power bi": "data_visualization", "powerbi": "data_visualization",
    "pandas": "pandas", "numpy": "numpy",
    "react": "react", "reacts": "react", "reactjs": "react",
    "vue": "vue", "vue.js": "vue", "vuejs": "vue",
    "redux": "redux", "tailwind": "tailwind",
    "html/css": "html_css", "html css": "html_css",
    "html": "html_css", "css": "html_css",
    "jest": "jest", "graphql": "graphql",
    "node.js": "nodejs", "nodejs": "nodejs", "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot", "springboot": "spring_boot",
    "rest api": "rest_api", "rest": "rest_api", "restapi": "rest_api",
    "microservices": "microservices",
    "sql": "sql", "mysql": "mysql", "mysq": "mysql",
    "postgresql": "postgresql", "postgres": "postgresql",
    "mongodb": "mongodb", "redis": "redis",
    "docker": "docker",
    "kubernetes": "kubernetes", "kubernates": "kubernetes", "k8s": "kubernetes",
    "ci/cd": "ci_cd", "cicd": "ci_cd", "ci cd": "ci_cd",
    "aws": "aws",
    "android": "android", "firebase": "firebase",
    "algorithms": "algorithms", "algoritms": "algorithms",
    "data structure": "data_structures", "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    "ui/ux": "ui_ux", "ui ux": "ui_ux", "figma": "figma",
}

# ─────────────────────────────────────────────
#  DATASET
# ─────────────────────────────────────────────
RESUMES = [
    ("Arjun Sharma",    "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"),
    ("Priya Nair",      "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"),
    ("Rahul Gupta",     "Java, Spring Boot, MySql, Microservices, Docker, kubernates"),
    ("Sneha Patel",     "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"),
    ("Vikram Singh",    "C++, Algoritms, Data Structure, competitive programming, python"),
    ("Ananya Krishnan", "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"),
    ("Karan Mehta",     "Python, Sklearn, XGboost, feature engineering, SQL, tableau"),
    ("Deepika Rao",     "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"),
    ("Aditya Kumar",    "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"),
    ("Meera Iyer",      "python, R, statistics, ML, regression, clustering, Power-BI"),
]

JDS = [
    ("JD-1", "Kakao",  "ML Engineer",
     "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization,"
     " NLP, BERT, Feature Engineering, Statistics"),
    ("JD-2", "Naver",  "Backend Engineer",
     "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes,"
     " REST API, CI/CD, Redis"),
    ("JD-3", "Line",   "Frontend Engineer",
     "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS,"
     " Node.js, GraphQL, Redux, Jest, AWS"),
]

# ─────────────────────────────────────────────
#  STEP 1 & 2  —  Normalize + Deduplicate
# ─────────────────────────────────────────────
# Sort keys longest-first so multi-word phrases are matched before sub-tokens
SORTED_KEYS = sorted(SKILL_ALIASES.keys(), key=lambda k: -len(k))

def normalize(raw_skills: str) -> list:
    tokens = [t.strip() for t in raw_skills.lower().split(",")]
    result, seen = [], set()
    for token in tokens:
        for key in SORTED_KEYS:
            if token == key:
                canon = SKILL_ALIASES[key]
                if canon not in seen:
                    seen.add(canon)
                    result.append(canon)
                break
    return result

normalized = [(name, normalize(raw)) for name, raw in RESUMES]

# ─────────────────────────────────────────────
#  STEP 3  —  Build Vocabulary
# ─────────────────────────────────────────────
vocab = sorted({skill for _, skills in normalized for skill in skills})

# ─────────────────────────────────────────────
#  STEP 4  —  Compute TF-IDF
# ─────────────────────────────────────────────
# TF  = 1 / N  (each skill appears exactly once after dedup)
# IDF = ln(10 / df)   — natural log, no smoothing

df  = {s: sum(1 for _, sk in normalized if s in sk) for s in vocab}
idf = {s: math.log(10 / df[s]) for s in vocab}

def tfidf_vector(skills: list) -> list:
    n = len(skills)
    return [(1 / n * idf[s]) if s in skills else 0.0 for s in vocab]

tfidf_vecs = [(name, tfidf_vector(skills)) for name, skills in normalized]

# ─────────────────────────────────────────────
#  STEP 5  —  Build JD Binary Vectors
# ─────────────────────────────────────────────
def jd_vector(raw_skills: str) -> list:
    jd_skills = set()
    for token in [t.strip() for t in raw_skills.lower().split(",")]:
        for key in SORTED_KEYS:
            if token == key:
                jd_skills.add(SKILL_ALIASES[key])
                break
    return [1 if s in jd_skills else 0 for s in vocab]

# ─────────────────────────────────────────────
#  STEP 6  —  Cosine Similarity & Ranking
# ─────────────────────────────────────────────
def cosine(a: list, b: list) -> float:
    dot  = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

def rank(jd_raw: str) -> list:
    jvec = jd_vector(jd_raw)
    scores = [(name, cosine(rvec, jvec)) for name, rvec in tfidf_vecs]
    return sorted(scores, key=lambda x: (-x[1], x[0]))

# ─────────────────────────────────────────────
#  OUTPUT
# ─────────────────────────────────────────────
for jd_id, company, role, raw in JDS:
    top3 = rank(raw)[:3]
    print(f"{jd_id} — {company} ({role})")
    print(", ".join(f"{name}({score:.2f})" for name, score in top3))
    print()

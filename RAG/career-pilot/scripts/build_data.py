"""Build the Career Pilot dataset from open sources.

    uv run python scripts/build_data.py            # download (if missing) + build
    uv run python scripts/build_data.py --no-download

Outputs
    data/careerpilot.db      SQLite: O*NET tables, Stack Overflow survey tables, roles, competencies, interview Q&A
    data/docs/**/*.md        text documents (role profiles, market snapshots, lessons, interview guides)
    data/manifest.json       source commits / checksums used for this build

All numbers in the market documents are computed from the survey data in code, never written by an LLM.
Sources and licences: see DATA_SOURCES.md.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sqlite3
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DOCS = ROOT / "data" / "docs"
DB = ROOT / "data" / "careerpilot.db"

ONET_URL = "https://www.onetcenter.org/dl_files/database/db_31_1_text.zip"
ONET_DIR = "db_31_1_text/"
SO_URL = "https://github.com/StackExchange/Survey/raw/refs/heads/main/packages/archive/2026/survey_results_public.csv"
REPOS = {
    "Generative-AI-For-Beginners": ("https://github.com/microsoft/Generative-AI-For-Beginners.git", r"^\d\d-[^/]+/README\.md$|^LICENSE$"),
    "AI-For-Beginners": ("https://github.com/microsoft/AI-For-Beginners.git", r"^lessons/[1-7]-[^/]+/(\d+-[^/]+/)?README\.md$|^LICENSE$"),
    "ML-For-Beginners": ("https://github.com/microsoft/ML-For-Beginners.git", r"^\d-[^/]+/\d+-[^/]+/README\.md$|^LICENSE$"),
    "huggingface-course": ("https://github.com/huggingface/course.git", r"^chapters/en/chapter(1|2|3|11|12)/[^/]+\.mdx$|^LICENSE$"),
    "ml-interviews": ("https://github.com/alirezadir/Machine-Learning-Interviews.git",
                      r"^src/(genai/.*|ml-fundamental|ml-depth|behavioral/behavior|MLC/ai-coding|MLSD/(ml-system-design|mlsd-metrics|mlsd-template))\.md$|^LICENSE$"),
    "ds-interviews": ("https://github.com/alexeygrigorev/data-science-interviews.git", r"^(theory|technical)\.md$|^LICENSE$"),
}
LICENSES = {
    "Generative-AI-For-Beginners": ("MIT", "https://github.com/microsoft/Generative-AI-For-Beginners"),
    "AI-For-Beginners": ("MIT", "https://github.com/microsoft/AI-For-Beginners"),
    "ML-For-Beginners": ("MIT", "https://github.com/microsoft/ML-For-Beginners"),
    "huggingface-course": ("Apache-2.0", "https://github.com/huggingface/course"),
    "ml-interviews": ("MIT", "https://github.com/alirezadir/Machine-Learning-Interviews"),
    "ds-interviews": ("CC-BY-4.0", "https://github.com/alexeygrigorev/data-science-interviews"),
}

# ----------------------------------------------------------------------------- roles (editorial mapping)
# O*NET has no "machine learning engineer" occupation, so each Career Pilot role maps to the closest O*NET-SOC
# codes and the closest Stack Overflow survey role(s). The mapping is ours and is stored in the `roles` table.
ROLES = [
    dict(role_id="ml-engineer", name="Machine Learning / AI Engineer", so_roles=["AI/ML engineer"],
         onet=["15-1221.00", "15-1252.00"], primary="15-1221.00"),
    dict(role_id="ai-app-developer", name="AI Application Developer (LLM apps and agents)",
         so_roles=["Developer, AI apps or physical AI"], onet=["15-1252.00"], primary="15-1252.00"),
    dict(role_id="data-scientist", name="Data Scientist", so_roles=["Data scientist"], onet=["15-2051.00", "15-2041.00"], primary="15-2051.00"),
    dict(role_id="data-analyst", name="Data / Business Analyst", so_roles=["Data or business analyst"],
         onet=["15-2051.01", "15-2031.00"], primary="15-2051.01"),
    dict(role_id="data-engineer", name="Data Engineer", so_roles=["Data engineer"], onet=["15-1243.00", "15-1243.01"], primary="15-1243.00"),
    dict(role_id="applied-scientist", name="Applied / Research Scientist", so_roles=["Applied scientist", "Academic researcher"],
         onet=["15-1221.00", "15-2021.00"], primary="15-1221.00"),
    dict(role_id="mlops-engineer", name="MLOps / Platform Engineer",
         so_roles=["DevOps engineer or professional", "Platform engineer", "Cloud infrastructure engineer"],
         onet=["15-1299.08", "15-1244.00"], primary="15-1299.08"),
    dict(role_id="ai-product-manager", name="AI Product Manager", so_roles=["Product manager"], onet=["15-1299.09", "11-3021.00"], primary="15-1299.09"),
]
EXTRA_SOC = ["15-1211.00", "15-1242.00", "19-1029.01", "17-2199.08"]

# ----------------------------------------------------------------------------- competency taxonomy (editorial)
# id -> (name, regex used to tag lessons, aliases used to understand the skills a user types)
COMP = {
    "python": ("Python programming", r"\bpython\b|\bnumpy\b|\bpandas\b", ["python", "numpy", "pandas", "jupyter", "scikit", "sklearn"]),
    "sql": ("SQL and databases", r"\bsql\b|relational|postgres|sqlite|mysql", ["sql", "postgres", "mysql", "sqlite", "database", "bigquery"]),
    "statistics": ("Statistics and probability", r"statistic|hypothesis test|bayes|probability (distribution|theory)", ["statistics", "probability", "hypothesis", "ab testing", "a/b"]),
    "math": ("Linear algebra and calculus", r"linear algebra|calculus|gradient|matrix|derivative", ["linear algebra", "calculus", "math", "matrices"]),
    "ml-fundamentals": ("Machine learning fundamentals", r"regression|classification|clustering|decision tree|supervised|unsupervised|overfit|cross-valid|feature", ["machine learning", "regression", "classification", "scikit", "xgboost", "random forest"]),
    "deep-learning": ("Deep learning", r"neural network|deep learning|\bcnn\b|\brnn\b|backprop|pytorch|tensorflow", ["deep learning", "pytorch", "tensorflow", "keras", "neural network", "cnn", "rnn"]),
    "nlp": ("Natural language processing", r"\bnlp\b|natural language|tokeniz|text classification|named entity", ["nlp", "natural language", "text mining", "spacy", "nltk"]),
    "transformers-llms": ("Transformers and LLMs", r"transformer|\bllm|large language model|attention|gpt|generative ai", ["transformer", "llm", "gpt", "bert", "hugging face", "huggingface", "openai api", "generative ai"]),
    "prompt-engineering": ("Prompt engineering", r"prompt", ["prompt", "prompting", "prompt engineering"]),
    "rag-search": ("RAG and vector search", r"\brag\b|retrieval|vector (database|store)|embedding|semantic search", ["rag", "retrieval", "vector", "embedding", "faiss", "chroma", "pinecone"]),
    "agents-tools": ("AI agents and tool use", r"\bagent|function calling|tool use|\bmcp\b|langgraph|orchestrat", ["agent", "langchain", "langgraph", "function calling", "mcp", "autogen", "crewai"]),
    "fine-tuning": ("Fine-tuning and alignment", r"fine-?tun|\blora\b|\bsft\b|rlhf|\bdpo\b|distill", ["fine-tuning", "finetuning", "lora", "peft", "rlhf", "sft"]),
    "evaluation": ("Evaluation and testing of ML/LLM systems", r"evaluat|\bmetrics?\b|benchmark|a/b", ["evaluation", "metrics", "benchmark", "testing", "mlflow", "ragas"]),
    "mlops": ("MLOps and deployment", r"deploy|mlops|serving|monitor|pipeline|docker|kubernetes|ci/cd|lifecycle|observab", ["mlops", "deployment", "docker", "kubernetes", "mlflow", "ci/cd", "airflow", "kubeflow"]),
    "cloud": ("Cloud platforms", r"\bcloud\b|azure|aws|gcp|google cloud", ["aws", "azure", "gcp", "cloud"]),
    "data-engineering": ("Data engineering and pipelines", r"data (pipeline|warehouse|lake|engineering)|\betl\b|spark|streaming|ingest", ["spark", "airflow", "etl", "dbt", "kafka", "data pipeline", "data warehouse"]),
    "data-analysis-viz": ("Data analysis and visualization", r"visuali[sz]|dashboard|exploratory|\beda\b|matplotlib|seaborn|power bi|tableau", ["tableau", "power bi", "matplotlib", "visualization", "dashboard", "excel", "eda"]),
    "computer-vision": ("Computer vision", r"computer vision|image classification|object detection|\bcnn\b|vision", ["computer vision", "opencv", "image", "yolo"]),
    "time-series": ("Time series", r"time series|forecast|arima", ["time series", "forecasting", "arima", "prophet"]),
    "responsible-ai": ("Responsible AI and safety", r"responsible|ethic|fairness|bias|safety|privacy|secur", ["responsible ai", "ethics", "fairness", "safety", "privacy", "security"]),
    "system-design": ("ML system design", r"system design|scalab|latency|trade-?off", ["system design", "architecture", "scalability"]),
    "software-engineering": ("Software engineering practices", r"\bgit\b|unit test|code review|\bapi\b|software engineering|\brest(ful)?\b", ["git", "api", "testing", "software engineering", "rest", "fastapi", "flask"]),
}
# role -> {competency: priority} where 3=core, 2=important, 1=nice to have. Editorial; evidence = O*NET + survey signals.
ROLE_COMP = {
    "ml-engineer": dict(python=3, **{"ml-fundamentals": 3, "deep-learning": 3, "math": 2, "mlops": 3, "evaluation": 2, "software-engineering": 3, "transformers-llms": 2, "sql": 2, "cloud": 2, "statistics": 2, "system-design": 2}),
    "ai-app-developer": dict(python=3, **{"transformers-llms": 3, "prompt-engineering": 3, "rag-search": 3, "agents-tools": 3, "evaluation": 3, "software-engineering": 3, "responsible-ai": 2, "cloud": 2, "mlops": 2, "sql": 1}),
    "data-scientist": dict(python=3, sql=3, statistics=3, **{"ml-fundamentals": 3, "data-analysis-viz": 3, "math": 2, "evaluation": 2, "deep-learning": 1, "time-series": 1}),
    "data-analyst": dict(sql=3, **{"data-analysis-viz": 3, "statistics": 3, "python": 2, "ml-fundamentals": 1, "time-series": 1}),
    "data-engineer": dict(sql=3, python=3, **{"data-engineering": 3, "cloud": 3, "software-engineering": 2, "mlops": 2}),
    "applied-scientist": dict(math=3, statistics=3, python=3, **{"ml-fundamentals": 3, "deep-learning": 3, "transformers-llms": 2, "nlp": 2, "computer-vision": 1, "evaluation": 3, "fine-tuning": 2}),
    "mlops-engineer": dict(mlops=3, cloud=3, python=3, **{"software-engineering": 3, "data-engineering": 2, "evaluation": 2, "system-design": 2, "sql": 1}),
    "ai-product-manager": dict(**{"responsible-ai": 3, "evaluation": 3, "transformers-llms": 2, "system-design": 2, "data-analysis-viz": 2, "statistics": 2, "prompt-engineering": 2, "rag-search": 1, "agents-tools": 1}),
}

TOOL_COLS = {  # survey column -> category stored in survey_tool
    "LanguagesHaveWorkedWith": "language", "DatabasesHaveWorkedWith": "database", "CloudPlatHaveWorkedWith": "cloud_or_devtool",
    "LLMHaveWorkedWith": "llm_provider", "AIOrchHaveWorkedWith": "ai_orchestration", "AIMemHaveWorkedWith": "ai_memory",
    "AIObsHaveWorkedWith": "ai_observability", "AICodeAgentHaveWorkedWith": "ai_code_agent", "KnowMgmtHaveWorkedWith": "knowledge_mgmt",
}


# ----------------------------------------------------------------------------- download
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        return
    print("downloading", url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "career-pilot-teaching-project"})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        f.write(r.read())


def git(*args: str, cwd: Path | None = None, retries: int = 3) -> str:
    """Run git, retrying transient network failures (blobless clones fetch files on demand)."""
    import time

    for attempt in range(retries):
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout.strip()
        if attempt == retries - 1:
            raise RuntimeError(f"git {' '.join(args[:3])}... failed: {r.stderr.strip()[-500:]}")
        time.sleep(3 * (attempt + 1))
    return ""


def clone_repo(name: str, url: str, pattern: str) -> None:
    """Blobless shallow clone, then check out only the files we need (one batched fetch)."""
    d = RAW / name
    if (d / ".done").exists():
        return
    print("cloning", name)
    if d.exists():
        import shutil
        shutil.rmtree(d, ignore_errors=True)
    git("clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout", url, str(d))
    files = [f for f in git("ls-tree", "-r", "--name-only", "HEAD", cwd=d).splitlines() if re.search(pattern, f)]
    git("sparse-checkout", "init", "--no-cone", cwd=d)
    r = subprocess.run(["git", "sparse-checkout", "set", "--no-cone", "--stdin"], cwd=d, input="\n".join("/" + f for f in files), text=True, capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    git("checkout", "-q", cwd=d)
    (d / ".done").write_text("ok")


def download_all() -> dict:
    manifest = {}
    fetch(ONET_URL, RAW / "onet_text.zip")
    fetch(SO_URL, RAW / "so_2026.csv")
    manifest["onet"] = {"url": ONET_URL, "sha256": sha256(RAW / "onet_text.zip"), "license": "CC BY 4.0", "version": "O*NET 31.1 Database"}
    manifest["stackoverflow_survey_2026"] = {"url": SO_URL, "sha256": sha256(RAW / "so_2026.csv"), "license": "ODbL 1.0"}
    for name, (url, pat) in REPOS.items():
        clone_repo(name, url, pat)
        manifest[name] = {"url": url, "commit": git("rev-parse", "HEAD", cwd=RAW / name), "license": LICENSES[name][0]}
    return manifest


# ----------------------------------------------------------------------------- text helpers
def clean_md(text: str) -> str:
    import unicodedata

    text = unicodedata.normalize("NFKC", text).replace("\u2010", "-").replace("\u00ad", "")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", text, flags=re.S | re.I)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                      # images
    text = re.sub(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)", "", text)          # badges
    text = re.sub(r"<(Youtube|CourseFloatingBanner|DocNotebookDropdown|Question|FrameworkSwitchCourse)[^>]*?/>", "", text)
    text = re.sub(r"</?(Tip|Tip warning|Youtube|figure|figcaption|p|div|details|summary|img|br|a|sub|sup|table|tr|td|th|center)[^>]*>", "", text, flags=re.I)
    text = re.sub(r"\[\[[a-z0-9-]+\]\]", "", text)                        # mdx heading anchors
    text = re.sub(r"\[([^\]]+)\]\((?!http)[^)]*\)", r"\1", text)            # relative links -> text
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def drop_sections(text: str, title_regex: str) -> str:
    out, skip, level = [], False, 0
    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            if skip and len(m.group(1)) <= level:
                skip = False
            if not skip and re.search(title_regex, m.group(2), re.I):
                skip, level = True, len(m.group(1))
        if not skip:
            out.append(line)
    return "\n".join(out)


def first_heading(text: str, fallback: str) -> str:
    m = re.search(r"^#\s+(.+)$", text, re.M)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else fallback


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def tag_competencies(title: str, body: str, topic: str = "") -> list[str]:
    """Editorial tagging: regex hits in the first 4000 characters, title/topic hits weigh 6x. A tag needs 3+ body hits or a title/topic hit,
    so a passing mention (e.g. 'sql' in a CV lesson) does not tag a lesson."""
    head, hay = (title + " " + topic).lower(), body[:4000].lower()
    hits = []
    for cid, (_, rx, _) in COMP.items():
        n, t = len(re.findall(rx, hay)), len(re.findall(rx, head))
        if n >= (12 if cid == 'python' else 3) or t:   # python appears in every code-heavy lesson: demand real emphasis
            hits.append((n + 6 * t, cid))
    hits.sort(reverse=True)
    return [c for sc, c in hits[:3] if sc >= 0.35 * hits[0][0]]   # drop incidental tags that score far below the main topic


def write_doc(folder: str, doc_id: str, meta: dict, body: str) -> Path:
    d = DOCS / folder
    d.mkdir(parents=True, exist_ok=True)
    fm = "\n".join(f"{k}: {v}" for k, v in meta.items() if v not in (None, ""))
    p = d / f"{doc_id}.md"
    p.write_text(f"---\ndoc_id: {doc_id}\n{fm}\n---\n{body.strip()}\n", encoding="utf-8")
    return p


# ----------------------------------------------------------------------------- O*NET
def load_onet() -> dict[str, pd.DataFrame]:
    z = zipfile.ZipFile(RAW / "onet_text.zip")
    rd = lambda n: pd.read_csv(io.BytesIO(z.read(ONET_DIR + n)), sep="\t", dtype=str, keep_default_na=False)
    return {n: rd(n + ".txt") for n in ["Occupation Data", "Essential Skills", "Knowledge", "Task Statements", "Software Skills",
                                        "Job Zones", "Job Zone Reference", "Related Occupations", "Job Titles", "Education"]}


def pivot_scale(df: pd.DataFrame, socs: list[str], name_col="Element Name") -> pd.DataFrame:
    d = df[df["O*NET-SOC Code"].isin(socs) & df["Scale ID"].isin(["IM", "LV"])]
    p = d.pivot_table(index=["O*NET-SOC Code", name_col], columns="Scale ID", values="Data Value", aggfunc="first").reset_index()
    p.columns.name = None
    p = p.rename(columns={"O*NET-SOC Code": "soc", name_col: "name", "IM": "importance", "LV": "level"})
    for c in ("importance", "level"):
        p[c] = pd.to_numeric(p.get(c), errors="coerce")
    return p.sort_values(["soc", "importance"], ascending=[True, False])


def build_onet_tables(con: sqlite3.Connection, o: dict, socs: list[str]) -> dict:
    occ = o["Occupation Data"]
    occ = occ[occ["O*NET-SOC Code"].isin(socs)].rename(columns={"O*NET-SOC Code": "soc", "Title": "title", "Description": "description"})
    zones = o["Job Zones"].rename(columns={"O*NET-SOC Code": "soc", "Job Zone": "job_zone"})[["soc", "job_zone"]]
    occ = occ.merge(zones, on="soc", how="left")
    occ.to_sql("onet_occupation", con, index=False, if_exists="replace")
    skills = pivot_scale(o["Essential Skills"], socs); skills.rename(columns={"name": "skill"}).to_sql("onet_skill", con, index=False, if_exists="replace")
    know = pivot_scale(o["Knowledge"], socs); know.rename(columns={"name": "knowledge_area"}).to_sql("onet_knowledge", con, index=False, if_exists="replace")
    t = o["Task Statements"]; t = t[t["O*NET-SOC Code"].isin(socs)]
    t = t.rename(columns={"O*NET-SOC Code": "soc", "Task": "task", "Task Type": "task_type"})[["soc", "task", "task_type"]]
    t.to_sql("onet_task", con, index=False, if_exists="replace")
    s = o["Software Skills"]; s = s[s["O*NET-SOC Code"].isin(socs)]
    s = s.rename(columns={"O*NET-SOC Code": "soc", "Workplace Example": "example", "Element Name": "category", "Hot Technology": "hot_technology", "In Demand": "in_demand"})
    s[["soc", "example", "category", "hot_technology", "in_demand"]].to_sql("onet_software", con, index=False, if_exists="replace")
    rel = o["Related Occupations"]; rel = rel[rel["O*NET-SOC Code"].isin(socs)]
    rel = rel.rename(columns={"O*NET-SOC Code": "soc", "Related O*NET-SOC Code": "related_soc", "Relatedness Tier": "tier", "Index": "rank"})
    rel.to_sql("onet_related", con, index=False, if_exists="replace")
    return {"occ": occ, "skills": skills, "know": know, "tasks": t, "soft": s, "zones": o["Job Zone Reference"], "titles": o["Job Titles"], "all_occ": o["Occupation Data"]}


def onet_role_docs(tabs: dict) -> int:
    occ, n = tabs["occ"], 0
    titles_all = dict(zip(tabs["all_occ"]["O*NET-SOC Code"], tabs["all_occ"]["Title"]))
    zref = tabs["zones"].set_index("Job Zone")
    for _, r in occ.iterrows():
        soc = r["soc"]
        sk = tabs["skills"][tabs["skills"].soc == soc].head(10)
        kn = tabs["know"][tabs["know"].soc == soc].head(8)
        ts = tabs["tasks"][(tabs["tasks"].soc == soc)].copy()
        ts["core"] = (ts.task_type == "Core").astype(int)
        ts = ts.sort_values("core", ascending=False).head(12)
        hot = tabs["soft"][(tabs["soft"].soc == soc) & (tabs["soft"].hot_technology == "Y")]
        hot_names = sorted(hot.example.unique())[:25]
        jt = tabs["titles"][tabs["titles"]["O*NET-SOC Code"] == soc]["Job Title"].head(12).tolist()
        zone = str(r.get("job_zone") or "")
        zline = ""
        if zone in zref.index:
            z = zref.loc[zone]
            zline = f"Job Zone {zone} ({z['Name']}). Education: {z['Education']} Experience: {z['Experience']}"
        rel = tabs.get("rel")
        body = [f"# {r['title']} (O*NET-SOC {soc})", "", "## Overview", r["description"], ""]
        body += ["## Typical tasks"] + [f"- {t}" for t in ts.task] + [""]
        body += ["## Key skills (O*NET importance, 1 to 5 scale)"] + [f"- {s.name}: importance {s.importance:.2f}, level {s.level:.2f}" for s in sk.itertuples()] + [""]
        body += ["## Key knowledge areas (O*NET importance, 1 to 5 scale)"] + [f"- {k.name}: importance {k.importance:.2f}, level {k.level:.2f}" for k in kn.itertuples()] + [""]
        if hot_names:
            body += ["## Hot technologies (employer-based, from job postings)", ", ".join(hot_names), ""]
        body += ["## Education and experience", zline or "Not available.", ""]
        if jt:
            body += ["## Sample job titles", ", ".join(jt), ""]
        meta = dict(title=r["title"], doc_type="role", source="O*NET 31.1 Database", license="CC BY 4.0",
                    url=f"https://www.onetonline.org/link/summary/{soc}", topic="occupation", level="", soc=soc,
                    attribution="This page includes information from the O*NET 31.1 Database by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA). Used under the CC BY 4.0 license.")
        write_doc("roles", f"ONET-{soc}", meta, "\n".join(body))
        n += 1
    return n


# ----------------------------------------------------------------------------- survey
def build_survey(con: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_csv(RAW / "so_2026.csv", low_memory=False, encoding="utf-8-sig")
    comp = pd.to_numeric(df["ConvertedCompYearly"], errors="coerce")
    resp = pd.DataFrame({
        "response_id": df["ResponseId"], "role": df["Role"], "country": df["Country"], "employment": df["Employment"],
        "work_exp_years": pd.to_numeric(df["WorkExp"], errors="coerce"), "years_coding": df["YearsCode"],
        "org_size": df["OrgSize"], "industry": df["Industry"], "learn_ai": df["LearnAI"], "ai_select": df["AISelect"],
        "learn_ai_how": df["LearnAIHow"], "education": df["Education"], "icorpm": df["ICorPM"],
        "comp_usd": comp, "comp_usd_clean": comp.where((comp >= 5000) & (comp <= 750000)),
    })  # Age and Gender are deliberately NOT loaded (protected attributes).
    resp.to_sql("survey_response", con, index=False, if_exists="replace")
    rows = []
    for col, cat in TOOL_COLS.items():
        s = df[["ResponseId", col]].dropna()
        for rid, val in zip(s["ResponseId"], s[col]):
            for tool in str(val).split(";"):
                tool = tool.strip()
                if tool:
                    rows.append((rid, cat, tool))
    pd.DataFrame(rows, columns=["response_id", "category", "tool"]).to_sql("survey_tool", con, index=False, if_exists="replace")
    con.execute("CREATE INDEX IF NOT EXISTS ix_tool ON survey_tool(response_id, category)")
    con.execute("CREATE INDEX IF NOT EXISTS ix_resp ON survey_response(role, country)")
    return resp


def pct(con, so_roles: list[str], cat: str, top=8) -> tuple[int, list[tuple[str, float]]]:
    ph = ",".join("?" * len(so_roles))
    n = con.execute(f"""SELECT COUNT(DISTINCT r.response_id) FROM survey_response r JOIN survey_tool t ON t.response_id=r.response_id
                        WHERE r.role IN ({ph}) AND t.category=?""", [*so_roles, cat]).fetchone()[0]
    rows = con.execute(f"""SELECT t.tool, COUNT(DISTINCT r.response_id) c FROM survey_response r JOIN survey_tool t ON t.response_id=r.response_id
                           WHERE r.role IN ({ph}) AND t.category=? GROUP BY t.tool ORDER BY c DESC LIMIT ?""", [*so_roles, cat, top]).fetchall()
    return n, [(t, 100.0 * c / n) for t, c in rows] if n else []


def market_docs(con: sqlite3.Connection) -> int:
    n_docs = 0
    for role in ROLES:
        roles = role["so_roles"]
        ph = ",".join("?" * len(roles))
        n_resp = con.execute(f"SELECT COUNT(*) FROM survey_response WHERE role IN ({ph})", roles).fetchone()[0]
        comp = pd.read_sql_query(f"SELECT country, comp_usd_clean c FROM survey_response WHERE role IN ({ph}) AND comp_usd_clean IS NOT NULL", con, params=roles)
        lines = [f"# Market snapshot: {role['name']}", "",
                 f"Source: Stack Overflow Developer Survey 2026 (ODbL 1.0), respondents whose role is {', '.join(repr(r) for r in roles)}. "
                 f"Respondents are self-selected, so these are survey results, not population statistics. Compensation is annual, converted to USD by Stack Overflow; "
                 f"values under 5,000 or over 750,000 USD are excluded as likely errors.", "",
                 "## Sample size", f"- Respondents with this role: {n_resp}", f"- With usable compensation: {len(comp)}", ""]
        if len(comp) >= 15:
            q = comp.c.quantile([.25, .5, .75])
            lines += ["## Compensation (USD per year, all countries)", f"- Median: {q[.5]:,.0f}; middle half between {q[.25]:,.0f} and {q[.75]:,.0f} (n={len(comp)})", ""]
            by = comp.groupby("country").c.agg(["count", "median"]).query("count >= 15").sort_values("count", ascending=False).head(6)
            if len(by):
                lines += ["## Median compensation by country (countries with at least 15 answers)"] + [f"- {c}: {m:,.0f} USD (n={int(n)})" for c, (n, m) in by.iterrows()] + [""]
        else:
            lines += ["## Compensation", f"- Not enough compensation answers (n={len(comp)}) for a reliable figure. Do not quote a salary for this role from this survey.", ""]
        for cat, head in [("language", "Languages worked with"), ("llm_provider", "LLM providers worked with"), ("ai_orchestration", "AI orchestration / agent frameworks worked with"),
                          ("ai_code_agent", "AI coding agents worked with"), ("database", "Databases worked with"), ("cloud_or_devtool", "Cloud platforms and build or deploy tools worked with")]:
            n, rows = pct(con, roles, cat, 8)
            if n >= 15 and rows:
                lines += [f"## {head} (share of the {n} role respondents who answered)"] + [f"- {t}: {p:.0f}%" for t, p in rows] + [""]
        learn = pd.read_sql_query(f"SELECT learn_ai FROM survey_response WHERE role IN ({ph}) AND learn_ai IS NOT NULL", con, params=roles)
        if len(learn) >= 15:
            v = learn.learn_ai.value_counts(normalize=True) * 100
            lines += [f"## How respondents learned about AI (n={len(learn)})"] + [f"- {k}: {x:.0f}%" for k, x in v.items()] + [""]
        meta = dict(title=f"Market snapshot: {role['name']}", doc_type="market", source="Stack Overflow Developer Survey 2026", license="ODbL 1.0",
                    url="https://survey.stackoverflow.co/", topic="market-data", role_id=role["role_id"], year=2026)
        write_doc("market", f"MKT-{role['role_id']}", meta, "\n".join(lines))
        n_docs += 1
    return n_docs


# ----------------------------------------------------------------------------- lessons and interview guides
def est_hours(words: int) -> float:
    """Editorial estimate: about 1 hour of study (reading, code, exercises) per 600 words, 1 to 6 hours. Not measured."""
    return min(6.0, max(1.0, round(words / 600 * 2) / 2))


def lesson_docs() -> list[dict]:
    index = []

    def add(repo: str, rel: str, doc_id: str, text: str, level: str, topic: str, title: str | None = None, min_words=120):
        text = clean_md(text)
        if len(text.split()) < min_words:
            return
        title = title or first_heading(text, topic)
        comps = tag_competencies(title, text, topic)
        lic, base = LICENSES[repo]
        meta = dict(title=title, doc_type="lesson", source=repo, license=lic, url=f"{base}/blob/HEAD/{rel}", topic=topic, level=level,
                    est_hours=est_hours(len(text.split())), competencies=",".join(comps))
        write_doc("lessons", doc_id, meta, text)
        index.append({"doc_id": doc_id, "title": title, "source": repo, "level": level, "topic": topic, "est_hours": meta["est_hours"], "competencies": comps, "url": meta["url"]})

    quiz = r"quiz|disclaimer|assignment|self[- ]study"
    d = RAW / "Generative-AI-For-Beginners"
    for p in sorted(d.glob("[0-9][0-9]-*/README.md")):
        if p.parent.name.startswith("00-"):
            continue
        add("Generative-AI-For-Beginners", f"{p.parent.name}/README.md", "GENAI-" + p.parent.name, drop_sections(p.read_text("utf-8"), quiz),
            "beginner", p.parent.name.split("-", 1)[1].replace("-", " "))
    d = RAW / "AI-For-Beginners" / "lessons"
    for p in sorted(d.glob("[1-7]-*/*/README.md")) + sorted(d.glob("[1-7]-*/README.md")):
        rel = p.relative_to(RAW / "AI-For-Beginners").as_posix()
        parts = p.relative_to(d).parts
        topic = parts[0].split("-", 1)[1]
        add("AI-For-Beginners", rel, "AI4B-" + slug("-".join(parts[:-1])), drop_sections(p.read_text("utf-8"), quiz), "beginner", topic)
    d = RAW / "ML-For-Beginners"
    for p in sorted(d.glob("[0-9]-*/[0-9]*-*/README.md")):
        parts = p.relative_to(d).parts
        add("ML-For-Beginners", p.relative_to(d).as_posix(), "ML4B-" + slug("-".join(parts[:-1])), drop_sections(p.read_text("utf-8"), quiz), "beginner", parts[0].split("-", 1)[1])
    d = RAW / "huggingface-course" / "chapters" / "en"
    chap_topics = {"chapter1": "transformer models", "chapter2": "using transformers", "chapter3": "fine-tuning a pretrained model",
                   "chapter11": "fine-tuning large language models", "chapter12": "reasoning models"}
    for p in sorted(d.glob("chapter*/*.mdx")):
        t = p.read_text("utf-8")
        if re.search(r"quiz|end-of-chapter|questions", p.stem + first_heading(t, ""), re.I):
            continue
        add("huggingface-course", p.relative_to(RAW / "huggingface-course").as_posix(), f"HFC-{p.parent.name}-{p.stem}", drop_sections(t, quiz), "intermediate",
            chap_topics.get(p.parent.name, p.parent.name), min_words=150)
    return index


def interview_docs(con: sqlite3.Connection) -> int:
    n = 0
    d = RAW / "ml-interviews"
    for p in sorted((d / "src").rglob("*.md")):
        rel = p.relative_to(d).as_posix()
        text = clean_md(re.sub(r"^\[← Back[^\n]*\n", "", p.read_text("utf-8"), flags=re.M))
        if len(text.split()) < 150:
            continue
        title = first_heading(text, p.stem)
        meta = dict(title=title, doc_type="interview", source="Machine-Learning-Interviews (alirezadir)", license="MIT", url=f"{LICENSES['ml-interviews'][1]}/blob/HEAD/{rel}",
                    topic=p.parent.name if p.parent.name != "src" else "ml", level="", competencies=",".join(tag_competencies(title, text)))
        write_doc("interview", "INT-" + slug(rel.replace("src/", "").replace(".md", "")), meta, text)
        n += 1
    # ds-interviews: parse "**Question? 👶**" + answer into a Q&A table and one guide document per file
    qa_rows = []
    for fname in ("theory.md", "technical.md"):
        text = (RAW / "ds-interviews" / fname).read_text("utf-8")
        cat_name = fname.replace(".md", "")
        category = None
        blocks = re.split(r"\n(?=\*\*[^\n]+\*\*\s*\n)", text)
        for b in blocks:
            h = re.match(r"^#{2,3}\s+(.*)", b)
            m = re.match(r"^\*\*(.+?)\s*(👶|⭐️?|🚀)?\*\*\s*\n(.*)", b, re.S)
            for hl in re.findall(r"^#{2,3}\s+(.+)$", b, re.M):
                category = clean_md(hl).strip()
            if m:
                q = clean_md(m.group(1)).strip()
                diff = {"👶": "easy", "⭐": "medium", "⭐️": "medium", "🚀": "expert"}.get(m.group(2) or "", "unrated")
                ans = re.split(r"\n#{2,3}\s", clean_md(re.sub(r"<br/?>", "", m.group(3))))[0].strip()
                if q.endswith("?") or len(q.split()) > 3:
                    qa_rows.append((f"DS-{len(qa_rows)+1:03d}", cat_name, category or cat_name, diff, q, ans))
    qa = pd.DataFrame(qa_rows, columns=["qa_id", "file", "category", "difficulty", "question", "answer"])
    qa = qa[qa.answer.str.split().str.len() >= 8]
    qa.to_sql("interview_qa", con, index=False, if_exists="replace")
    for cat, g in qa.groupby("category"):
        body = [f"# Data science interview questions: {cat}", ""]
        for r in g.itertuples():
            body += [f"## {r.question} ({r.difficulty})", r.answer, ""]
        meta = dict(title=f"Interview Q and A: {cat}", doc_type="interview", source="data-science-interviews (alexeygrigorev)", license="CC BY 4.0",
                    url=LICENSES["ds-interviews"][1], topic=cat, level="", competencies=",".join(tag_competencies(cat, "\n".join(g.question))),
                    attribution="Questions and answers from github.com/alexeygrigorev/data-science-interviews, CC BY 4.0. Answers are community written, double check them.")
        write_doc("interview", "INT-DS-" + slug(cat), meta, "\n".join(body))
        n += 1
    return n


# ----------------------------------------------------------------------------- schema notes, roles, competencies
SCHEMA_NOTES = {
    "onet_occupation": ("O*NET occupations in scope (US Department of Labor, CC BY 4.0)", {"soc": "O*NET-SOC code, e.g. 15-2051.00", "title": "occupation title", "description": "official description", "job_zone": "1 (little prep) to 5 (extensive prep) typical education and experience"}),
    "onet_skill": ("Skill ratings per occupation", {"soc": "O*NET-SOC code", "skill": "skill name", "importance": "1 to 5", "level": "0 to 7"}),
    "onet_knowledge": ("Knowledge areas per occupation", {"soc": "O*NET-SOC code", "knowledge_area": "area name", "importance": "1 to 5", "level": "0 to 7"}),
    "onet_task": ("Task statements per occupation", {"soc": "O*NET-SOC code", "task": "task text", "task_type": "Core or Supplemental"}),
    "onet_software": ("Software and technologies used per occupation", {"soc": "O*NET-SOC code", "example": "product name", "category": "technology category", "hot_technology": "Y if employers frequently list it", "in_demand": "Y if in demand"}),
    "onet_related": ("Related occupations", {"soc": "O*NET-SOC code", "related_soc": "related code", "tier": "relatedness tier", "rank": "order"}),
    "survey_response": ("One row per Stack Overflow Developer Survey 2026 respondent (ODbL 1.0). No age or gender.", {"response_id": "id", "role": "self-reported role", "country": "country", "employment": "employment status", "work_exp_years": "years of professional experience", "years_coding": "years coding", "org_size": "organisation size", "industry": "industry", "learn_ai": "whether they learn AI on their own or at work", "ai_select": "AI tool categories used", "learn_ai_how": "how they learned AI", "education": "education level", "icorpm": "individual contributor or manager", "comp_usd": "annual compensation in USD as given", "comp_usd_clean": "comp_usd between 5,000 and 750,000, else NULL. Use this for salary statistics"}),
    "survey_tool": ("One row per respondent and tool, from the multi-select questions", {"response_id": "join to survey_response", "category": "language, database, cloud_or_devtool (cloud platforms plus tools such as pip, Docker, npm), llm_provider, ai_orchestration, ai_memory, ai_observability, ai_code_agent, knowledge_mgmt", "tool": "tool name"}),
    "roles": ("Career Pilot target roles and their mapping to O*NET codes and survey roles (editorial mapping by this project)", {"role_id": "id", "name": "role name", "so_roles": "semicolon separated survey Role values", "onet_codes": "semicolon separated O*NET-SOC codes", "primary_soc": "main O*NET code", "mapping_note": "how the mapping was made"}),
    "competency": ("Competency taxonomy used for skill-gap analysis (editorial)", {"competency_id": "id", "name": "display name", "aliases": "phrases that map a user's stated skill to this competency"}),
    "role_competency": ("Competencies each role needs (editorial; 3 core, 2 important, 1 nice to have)", {"role_id": "role", "competency_id": "competency", "priority": "3, 2 or 1"}),
    "lesson": ("Open lessons that can close a gap", {"doc_id": "document id", "title": "lesson title", "source": "course repository", "level": "beginner or intermediate", "topic": "topic", "est_hours": "estimated study time in hours (editorial estimate: about 1 hour per 600 words, 1 to 6)", "competencies": "comma separated competency ids", "url": "link to the lesson"}),
    "interview_qa": ("Data science interview questions with community answers (CC BY 4.0)", {"qa_id": "id", "file": "theory or technical", "category": "topic", "difficulty": "easy, medium, expert", "question": "question", "answer": "community answer"}),
}


def build_meta_tables(con: sqlite3.Connection, lessons: list[dict]) -> None:
    pd.DataFrame([dict(role_id=r["role_id"], name=r["name"], so_roles=";".join(r["so_roles"]), onet_codes=";".join(r["onet"]), primary_soc=r["primary"],
                       mapping_note="O*NET has no dedicated ML/AI engineer occupation; mapped to the closest O*NET-SOC codes and survey roles.") for r in ROLES]).to_sql("roles", con, index=False, if_exists="replace")
    pd.DataFrame([dict(competency_id=k, name=v[0], aliases=";".join(v[2])) for k, v in COMP.items()]).to_sql("competency", con, index=False, if_exists="replace")
    pd.DataFrame([dict(role_id=r, competency_id=c, priority=p) for r, d in ROLE_COMP.items() for c, p in d.items()]).to_sql("role_competency", con, index=False, if_exists="replace")
    pd.DataFrame([{**l, "competencies": ",".join(l["competencies"])} for l in lessons]).to_sql("lesson", con, index=False, if_exists="replace")
    rows = [(t, c, d) for t, (desc, cols) in SCHEMA_NOTES.items() for c, d in cols.items()]
    pd.DataFrame(rows, columns=["table_name", "column_name", "description"]).to_sql("schema_notes", con, index=False, if_exists="replace")
    pd.DataFrame([(t, d) for t, (d, _) in SCHEMA_NOTES.items()], columns=["table_name", "description"]).to_sql("table_notes", con, index=False, if_exists="replace")


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = {} if args.no_download else download_all()
    import shutil
    if DOCS.exists():
        shutil.rmtree(DOCS)
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    socs = sorted({c for r in ROLES for c in r["onet"]} | set(EXTRA_SOC))
    o = load_onet()
    tabs = build_onet_tables(con, o, socs)
    n_roles = onet_role_docs(tabs)
    build_survey(con)
    n_mkt = market_docs(con)
    lessons = lesson_docs()
    n_int = interview_docs(con)
    build_meta_tables(con, lessons)
    con.commit()
    if manifest:
        (ROOT / "data" / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY 1")}
    print(f"docs: roles={n_roles} market={n_mkt} lessons={len(lessons)} interview={n_int}")
    print("tables:", counts)


if __name__ == "__main__":
    main()

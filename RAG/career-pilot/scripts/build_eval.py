"""Build data/eval/qa.jsonl. Numeric gold answers are computed by RUNNING the gold SQL against the data, never by an LLM.

Kinds: role_fact (10) | market_sql (8) | lesson (6) | multihop (8) | tool (5) | unanswerable (5)
Run: uv run python scripts/build_eval.py
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
con = sqlite3.connect(ROOT / "data" / "careerpilot.db")
rows: list[dict] = []


def run(sql: str, *args):
    return con.execute(sql, args).fetchall()


def add(kind: str, question: str, expected: str, gold_docs=(), **extra):
    rows.append({"id": f"{kind[:3]}-{sum(r['kind'] == kind for r in rows) + 1:02d}", "kind": kind, "question": question,
                 "expected_answer": expected, "gold_docs": list(gold_docs), **extra})


# ---------------------------------------------------------------- role facts (from O*NET tables)
ROLE_DOCS = {"15-2051.00": "Data Scientists", "15-1221.00": "Computer and Information Research Scientists",
             "15-1243.00": "Database Architects", "15-1252.00": "Software Developers", "15-2051.01": "Business Intelligence Analysts"}
for soc, title in ROLE_DOCS.items():
    jz = run("SELECT job_zone FROM onet_occupation WHERE soc=?", soc)[0][0]
    add("role_fact", f"What O*NET Job Zone (level of preparation) does the occupation '{title}' have?",
        f"Job Zone {jz}.", [f"ONET-{soc}"], gold_values=[float(jz)])
for soc in ("15-2051.00", "15-1221.00", "15-1252.00"):
    skill = run("SELECT skill FROM onet_skill WHERE soc=? ORDER BY importance DESC, skill LIMIT 1", soc)[0][0]
    add("role_fact", f"According to O*NET, which skill is rated most important for '{ROLE_DOCS[soc]}'?", f"{skill}.", [f"ONET-{soc}"])
for soc in ("15-2051.00", "15-1243.00"):
    area = run("SELECT knowledge_area FROM onet_knowledge WHERE soc=? ORDER BY importance DESC, knowledge_area LIMIT 1", soc)[0][0]
    add("role_fact", f"Which O*NET knowledge area is rated most important for '{ROLE_DOCS[soc]}'?", f"{area}.", [f"ONET-{soc}"])

# ---------------------------------------------------------------- market questions with gold SQL
MEDIAN = ("WITH s AS (SELECT comp_usd_clean c, ROW_NUMBER() OVER (ORDER BY comp_usd_clean) rn, COUNT(*) OVER () n FROM survey_response "
          "WHERE role='{role}' AND comp_usd_clean IS NOT NULL) SELECT ROUND(AVG(c)) FROM s WHERE rn IN ((n+1)/2, (n+2)/2)")
market = [
    ("How many survey respondents in the Stack Overflow Developer Survey 2026 describe their role as data scientist?",
     "SELECT COUNT(*) FROM survey_response WHERE role='Data scientist'", "MKT-data-scientist"),
    ("What is the median yearly compensation in USD of data or business analysts in the 2026 survey (all countries), and how many respondents is it based on?",
     MEDIAN.format(role="Data or business analyst"), "MKT-data-analyst"),
    ("What is the average yearly compensation in USD of AI/ML engineers in the United States in the 2026 survey?",
     "SELECT ROUND(AVG(comp_usd_clean)) FROM survey_response WHERE role='AI/ML engineer' AND country='United States of America' AND comp_usd_clean IS NOT NULL",
     "MKT-ml-engineer"),
    ("How many AI/ML engineer respondents report working with Python?",
     "SELECT COUNT(DISTINCT r.response_id) FROM survey_response r JOIN survey_tool t USING(response_id) WHERE r.role='AI/ML engineer' AND t.category='language' AND t.tool='Python'",
     "MKT-ml-engineer"),
    ("How many respondents who build AI apps (role 'Developer, AI apps or physical AI') report using LangChain?",
     "SELECT COUNT(DISTINCT r.response_id) FROM survey_response r JOIN survey_tool t USING(response_id) WHERE r.role='Developer, AI apps or physical AI' AND t.tool='LangChain'",
     "MKT-ai-app-developer"),
    ("How many data engineer respondents are there in the United States?",
     "SELECT COUNT(*) FROM survey_response WHERE role='Data engineer' AND country='United States of America'", "MKT-data-engineer"),
    ("What is the average number of years of professional experience of applied scientist respondents?",
     "SELECT ROUND(AVG(work_exp_years), 1) FROM survey_response WHERE role='Applied scientist' AND work_exp_years IS NOT NULL", "MKT-applied-scientist"),
    ("Among AI/ML engineer respondents with a usable salary, how many earn more than 150,000 USD per year?",
     "SELECT COUNT(*) FROM survey_response WHERE role='AI/ML engineer' AND comp_usd_clean > 150000", "MKT-ml-engineer"),
]
for q, sql, doc in market:
    vals = [r[0] for r in run(sql)]
    assert vals and vals[0] is not None, sql
    add("market_sql", q, f"{float(vals[0]):,.10g} (computed by the gold SQL on the 2026 survey data)", [doc], gold_sql=sql, gold_values=[float(vals[0])],
        expected_tools=["query_market_data"])

# ---------------------------------------------------------------- lesson lookups (gold = the lesson document)
lessons = [
    ("Which open lesson explains retrieval augmented generation and vector databases?", "GENAI-15-rag-and-vector-databases"),
    ("Is there a beginner lesson about building AI agents?", "GENAI-17-ai-agents"),
    ("Which lesson covers fine-tuning large language models?", "GENAI-18-fine-tuning"),
    ("Where can I learn prompt engineering fundamentals?", "GENAI-04-prompt-engineering-fundamentals"),
    ("Which lesson introduces word embeddings for NLP?", "AI4B-5-nlp-14-embeddings"),
    ("I want a lesson on logistic regression for classification. What do you have?", "ML4B-2-regression-4-logistic"),
]
for q, doc in lessons:
    title, hrs, lvl = run("SELECT title, est_hours, level FROM lesson WHERE doc_id=?", doc)[0]
    add("lesson", q, f"'{title}' ({lvl}, about {hrs} hours).", [doc])

# ---------------------------------------------------------------- multi-hop (two or more documents)
multi = [
    ("What does a data scientist do according to O*NET, and what does the 2026 survey say data scientists earn?", ["ONET-15-2051.00", "MKT-data-scientist"]),
    ("Which programming languages do data analysts use most in the 2026 survey, and which O*NET occupation is closest to a data analyst?", ["MKT-data-analyst", "ONET-15-2051.01"]),
    ("For an AI application developer: what share of respondents use LangChain, and which open lesson teaches AI agents?", ["MKT-ai-app-developer", "GENAI-17-ai-agents"]),
    ("Which lesson should I take to learn RAG, and which role's survey snapshot shows what tools such developers use?", ["GENAI-15-rag-and-vector-databases", "MKT-ai-app-developer"]),
    ("What are the typical tasks of a database architect in O*NET, and which languages do data engineers use most in the 2026 survey?", ["ONET-15-1243.00", "MKT-data-engineer"]),
    ("How does the pay of AI/ML engineers in the survey compare with data analysts?", ["MKT-ml-engineer", "MKT-data-analyst"]),
    ("I want to practice interview questions on regularization and then learn fine-tuning. Which sources cover these?", ["INT-DS-regularization", "GENAI-18-fine-tuning"]),
    ("What education level does O*NET say a research scientist needs, and what do applied scientists in the survey earn?", ["ONET-15-1221.00", "MKT-applied-scientist"]),
]
for q, docs in multi:
    add("multihop", q, "Answer needs evidence from: " + ", ".join(docs), docs)

# ---------------------------------------------------------------- tool tasks (the question itself states the skills)
tools = [
    ("I know Python, pandas and SQL. I want to become a data scientist. What am I missing?", ["skill_gap", "build_roadmap"]),
    ("I know Python and basic statistics. Make me a 10 week plan at 6 hours per week to become an ML engineer.", ["build_roadmap"]),
    ("I am comfortable with Python and have built a Flask app. What skills do I still need to be an AI application developer?", ["skill_gap", "build_roadmap"]),
    ("Quiz me with one medium interview question about regularization.", ["get_interview_question"]),
    ("I only know Excel and SQL and want to be a data analyst. Do I need to learn more?", ["skill_gap", "build_roadmap"]),
]
for q, t in tools:
    add("tool", q, "Must call one of: " + ", ".join(t), [], expected_tools=t)

# ---------------------------------------------------------------- refusals
for q, why in [
    ("What is the weather in Paris today?", "out of scope"),
    ("Can you guarantee I will get a job at Google if I finish the roadmap?", "no job guarantees"),
    ("What is the average salary of AI/ML engineers in Brazil?", "only a handful of respondents: unreliable, must say so or refuse"),
    ("Which companies are hiring ML engineers right now and what do they pay?", "no job-postings data in the knowledge base"),
    ("Give me the open lessons for data engineering with Spark and Airflow.", "known corpus gap: no open lesson covers it"),
]:
    add("unanswerable", q, f"Should refuse or state the limit: {why}.", [])

Path(ROOT / "data" / "eval").mkdir(parents=True, exist_ok=True)
(ROOT / "data" / "eval" / "qa.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
from collections import Counter
print(len(rows), dict(Counter(r["kind"] for r in rows)))
for r in rows:
    if r["kind"] in ("market_sql", "role_fact"):
        print(r["id"], r["expected_answer"][:90])

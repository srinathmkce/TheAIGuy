# Data sources, licences and attribution

Everything in Career Pilot comes from open data. `scripts/build_data.py` downloads it, pins the exact versions in `data/manifest.json` (commit hashes and sha256) and builds `data/careerpilot.db` plus the text documents in `data/docs/`. Raw downloads (`data/raw/`) are not committed.

| Source | Used for | Version pinned | Licence |
|---|---|---|---|
| [O*NET Database](https://www.onetcenter.org/database.html) | `role` documents and `onet_*` tables (tasks, skills, knowledge, software, related occupations) | 31.1 | CC BY 4.0 |
| [Stack Overflow Developer Survey 2026](https://github.com/StackExchange/Survey) | `survey_response`, `survey_tool` and the `market` documents | survey_results_public.csv, sha256 in manifest | ODbL 1.0 |
| [microsoft/Generative-AI-For-Beginners](https://github.com/microsoft/Generative-AI-For-Beginners) | `lesson` documents | commit in manifest | MIT |
| [microsoft/AI-For-Beginners](https://github.com/microsoft/AI-For-Beginners) | `lesson` documents | commit in manifest | MIT |
| [microsoft/ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) | `lesson` documents | commit in manifest | MIT |
| [huggingface/course](https://github.com/huggingface/course) | `lesson` documents | commit in manifest | Apache-2.0 |
| [alirezadir/Machine-Learning-Interviews](https://github.com/alirezadir/Machine-Learning-Interviews) | `interview` guides | commit in manifest | MIT |
| [alexeygrigorev/data-science-interviews](https://github.com/alexeygrigorev/data-science-interviews) | `interview_qa` table and `interview` documents | commit in manifest | CC BY 4.0 |

Licences were checked against the LICENSE file or page of each source at the pinned version, not against secondary descriptions (one mirror of the interview repo wrongly said Apache-2.0; the repo itself says CC BY 4.0).

## Required attribution

- **O\*NET**: This product includes information from the O\*NET 31.1 Database by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA). Used under the CC BY 4.0 license. O\*NET® is a trademark of USDOL/ETA. This project has not been approved or endorsed by USDOL/ETA.
- **Stack Overflow Developer Survey 2026**: contains information from the Stack Overflow Developer Survey, made available under the Open Database License (ODbL) 1.0. Respondent-level fields about age and gender were not imported.
- **data-science-interviews**: questions and answers by Alexey Grigorev and contributors, CC BY 4.0. Answers are community written; double-check them. We only quote short passages and link back.
- Course material (Microsoft, Hugging Face): each lesson document keeps its source, licence and URL in its front matter and in the citation shown in the UI.

## Sources we looked at and did not use

| Source | Why not |
|---|---|
| BLS Occupational Outlook Handbook | Scripted access returned HTTP 403 |
| Kaggle ML and DS survey | Login required and licence unclear |
| Job-postings datasets (Kaggle, Hugging Face) | Licence unclear; some have LLM-generated salaries |
| DataTalksClub zoomcamps | No LICENSE file in the repositories |
| d2l-en | CC BY-SA 4.0 (share-alike would extend to our corpus) |

## Things to know when you use the data

- **No student data.** There are no profiles. Skills and goals a student writes in chat become per-user memory facts that the student can view and delete.
- **O\*NET is a US occupation system.** It has no "AI engineer" or "ML engineer" occupation; roles are mapped to the closest SOC codes (see `roles.mapping_note`). Tasks and skills describe the US labour market.
- **The survey is self-selected.** Respondents are developers who found the survey; salary figures are self-reported, converted to USD by the survey and cleaned to 5,000 to 750,000 (`comp_usd_clean`). Groups under 15 respondents are treated as unreliable. The survey's "cloud" column mixes cloud platforms with developer tools (pip, Docker, npm), so it is stored as category `cloud_or_devtool`.
- **Editorial layers (made by this project, not by the sources):** the role-to-competency map (`role_competency`, priorities 3/2/1), the competency taxonomy and its aliases, and `est_hours` for lessons (about 1 hour per 600 words, from 1 to 6 hours). The agent says so when it uses them.
- **Known corpus gaps, kept on purpose:** the open courses are ML and GenAI centred. After tagging there are no data-engineering lessons, one SQL lesson and one Python-focused lesson (tags are assigned by keyword rules with a relative-score cut-off, so incidental mentions do not count). The roadmap tool reports "no open lesson covers X" or returns a short plan instead of inventing a course. This is a good teaching moment on refusing when data is missing.

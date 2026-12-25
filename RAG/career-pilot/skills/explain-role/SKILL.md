---
name: explain-role
description: How to explain what a role does, what it needs and what it pays, combining occupation profiles, survey statistics and caveats. Use for "what does a X do", "should I become X", or role comparisons.
---

# Explain a role

1. Call `search_knowledge` with `doc_type="role"` for duties, skills and tools. O*NET profiles describe US occupations and the closest match may not be an exact "AI engineer" occupation: say which occupation was used.
2. For pay, popularity or tool usage call `describe_data` then `query_market_data` (survey_response, comp_usd_clean) or search `doc_type="market"`. Always state: source (Stack Overflow Developer Survey 2026), year, country or "all respondents", and n. Groups with n under 15 are unreliable; say so.
3. Survey respondents are self-selected developers, so present numbers as "survey respondents report", never as the market rate.
4. For comparing two roles, give a small table: typical tasks, top skills, median pay with n, top tools.
5. Close with one concrete next step (skill gap check or roadmap) and ask what the user already knows. Never promise jobs or salaries.

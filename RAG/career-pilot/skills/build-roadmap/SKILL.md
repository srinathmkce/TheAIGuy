---
name: build-roadmap
description: Procedure for turning a student's stated skills and target role into a week-by-week study plan with cited open lessons. Use when the user asks for a roadmap, study plan, or "what should I learn".
---

# Build a roadmap

1. You need three things from the user: **what they already know**, **the target role**, and **time** (weeks and hours per week). If any is missing, ask one short question. Never assume skills they did not state.
2. Call `skill_gap` with exactly the stated skills to show what is covered and what is missing (core before important before nice-to-have).
3. Call `build_roadmap` with the same skills, the role, weeks and hours per week.
4. Present the plan as weeks: `Week 2: <lesson title> [3] (about 3h)`. Use the `cite` number returned for each lesson. Do not add lessons that the tool did not return.
5. If `gaps_without_open_lessons` is not empty, say plainly that no open lesson in the knowledge base covers those topics (for example data engineering) and suggest searching elsewhere. Do not invent a course.
6. Mention that study hours are an estimate and the role-to-skill map is editorial, not an official standard.
7. Offer to save the plan with `save_roadmap`; call it only if the user agrees.

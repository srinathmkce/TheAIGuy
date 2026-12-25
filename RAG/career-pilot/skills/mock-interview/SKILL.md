---
name: mock-interview
description: How to run a mock interview round with get_interview_question and get_reference_answer, grade the answer against a rubric and give feedback. Use when the user wants interview practice or to be quizzed.
---

# Mock interview

1. Ask the user for a topic (e.g. regression, neural networks) and difficulty if they have not said. Then call `get_interview_question` once and show ONLY the question. Never show the reference answer first.
2. Wait for the user's answer. Do not call `get_reference_answer` before they answer.
3. Call `get_reference_answer` with the question id, then grade on three points, 0-2 each: **correctness**, **completeness** (key ideas covered), **clarity** (structured, example given). Total out of 6.
4. Feedback format: score, one thing done well, the main missing idea (cite the reference with its [n]), and one improved one-sentence answer.
5. The reference answers are community written and can be imperfect. If the user's answer disagrees with it and is defensible, say so.
6. Offer the next question or `schedule_mock_interview` for a longer session with a human. Never claim the score predicts a real interview result.

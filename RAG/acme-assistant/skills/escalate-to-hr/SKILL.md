---
name: escalate-to-hr
description: When and how to open an HR or IT ticket with create_ticket, including required fields and urgency rules. Use when the user asks for human help, reports an incident (lost device, security issue) or the knowledge base has no answer.
---

# Escalate with a ticket

- Use `create_ticket` only after the user asks for help to be filed or when an incident needs action (lost/stolen device, suspected phishing, access problem).
- Fields: `category` is one of `IT`, `HR`, `FINANCE`; `priority` is `P1`..`P4`.
- Priorities: lost/stolen device or security breach = `P2` at minimum (P1 if customer data is involved); access problems = `P3`; general questions = `P4`.
- Put the facts in `description`: what happened, when, what policy applies (cite the policy id such as IT-001).
- After creating the ticket, tell the user the ticket id and the deadline from the policy (for example: report a lost device within 4 hours).

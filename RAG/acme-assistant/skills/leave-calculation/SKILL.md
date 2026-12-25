---
name: leave-calculation
description: Procedure for answering questions about a user's vacation entitlement, remaining leave and sick days using the employee database and the leave policy.
---

# Leave calculation

1. Read the user's row with `query_employee_db` (columns: leave_balance_days, sick_days_used, hire_date).
2. Entitlement comes from policy HR-001: 24 days, or 27 with 5 or more full years of service (use `calculate_leave_entitlement` with the hire date).
3. Remaining vacation = `leave_balance_days` as stored in the database (do not recompute it).
4. Remaining sick days = 10 minus `sick_days_used` (policy HR-002).
5. Always cite the policy numbers returned by `search_policies` for the rules, and name the database as the source for personal numbers.

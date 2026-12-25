"""Generate the Acme Corp knowledge base (policy docs) and employee DB. Deterministic, no LLM calls."""
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POL = ROOT / "data" / "policies"

# (id, title, department, effective_date, status, body)
DOCS = [
("HR-001", "Annual Leave Policy", "HR", "2024-01-01", "active", """
## Entitlement
Full-time employees receive 24 paid vacation days per calendar year. Employees with 5 or more years of service receive 3 additional days (27 days in total). Leave accrues at 2 days per month; employees who join mid-year receive a pro-rated entitlement.

## Requests and approval
Leave of up to 5 consecutive working days needs manager approval in the HR portal. Leave of more than 5 consecutive working days needs manager approval and at least 14 calendar days of notice.

## Carry-over
Up to 5 unused days may be carried over to the next year and must be used by 31 March, after which they expire. Unused days beyond the carry-over limit are forfeited. On resignation, unused leave is paid out as described in HR-010.

## Related
Sick leave is covered in HR-002. Company holidays are listed in GEN-001 and do not count against annual leave.
"""),
("HR-002", "Sick Leave Policy", "HR", "2024-01-01", "active", """
## Entitlement
Every employee receives 10 paid sick days per calendar year. Sick days do not carry over.

## Notification and evidence
Notify your manager before the start of your working day. A doctor's note is required after 3 consecutive sick days.

## Long-term illness
If an illness lasts more than 15 working days, the absence is handled under medical leave: contact HR Benefits, who will coordinate with the insurer described in HR-008.
"""),
("HR-003", "Parental Leave Policy", "HR", "2024-03-01", "active", """
## Entitlement
The primary caregiver receives 16 weeks of fully paid leave; the secondary caregiver receives 6 weeks of fully paid leave. This applies to birth and adoption.

## Eligibility and notice
Employees need at least 12 months of service. Give HR at least 8 weeks of written notice. Leave must start within 12 months of the birth or adoption and may be taken in up to two blocks.

## Benefits during leave
Health insurance (HR-008) continues unchanged and the 401(k) match continues on paid leave. Annual leave accrues as normal during parental leave.
"""),
("HR-004", "Remote Work Policy (2024)", "HR", "2024-06-01", "active", """
## Hybrid default
Employees may work remotely up to 3 days per week. Fully remote arrangements require VP approval and are reviewed annually.

## Working from abroad
Working remotely from another country is allowed for a maximum of 30 days per calendar year per country. It needs manager approval, a tax and payroll review by Finance (see FIN-003) and the VPN requirements in IT-002 must be met. Requests must be submitted at least 20 business days in advance.

## Home office support
New remote workers receive a one-time $500 home office stipend and a $40 monthly internet allowance, both claimed through the process in FIN-001.

## Supersedes
This policy replaces the Remote Work Policy of 2022 (HR-004-2022).
"""),
("HR-004-2022", "Remote Work Policy (2022, superseded)", "HR", "2022-02-01", "superseded", """
## Status
SUPERSEDED by HR-004 (2024). Kept for audit purposes only.

## Rules at the time
Employees could work remotely up to 2 days per week. Working from abroad was not permitted. There was no home office stipend.
"""),
("HR-005", "Performance Review Policy", "HR", "2024-01-01", "active", """
## Cycle
Performance reviews run twice per year, in June (mid-year) and December (annual). Ratings use a 1-5 scale, where 3 means meets expectations.

## Improvement plans
An employee rated 1 or 2 may be placed on a 60-day performance improvement plan (PIP) defined by the manager and HR.

## Promotions
Promotion decisions are made only in the December cycle and need a rating of 4 or higher in two consecutive reviews.
"""),
("HR-006", "New Hire Onboarding", "HR", "2024-02-01", "active", """
## Before day one
IT prepares the laptop and accounts so that they are ready on the first day (see IT-001). The manager assigns an onboarding buddy.

## First 30 days
Mandatory security awareness training must be completed within 7 days of joining (IT-002). Benefits enrollment must be completed within 30 days (HR-008).

## 90-day plan
Each new hire agrees a 90-day plan with their manager in the first week, reviewed at 30, 60 and 90 days. The probation period is 90 days.
"""),
("HR-007", "Code of Conduct and Whistleblower Policy", "HR", "2023-09-01", "active", """
## Expected behaviour
Employees must act honestly, avoid conflicts of interest and treat colleagues with respect. Gifts above $100 from vendors must be declared to Compliance (see also FIN-004).

## Reporting concerns
Concerns can be reported to your manager, to HR, or anonymously through the ethics hotline at ethics@acme.example. Retaliation against anyone who reports in good faith is prohibited.

## Investigation
Compliance acknowledges a report within 3 business days and aims to complete the investigation within 30 days.
"""),
("HR-008", "Benefits Guide", "HR", "2024-01-01", "active", """
## Health insurance
Acme pays 80% of the premium for employees and 50% for dependents. Enrollment is open for 30 days after joining and during the annual open enrollment in November.

## Retirement
Acme matches 401(k) contributions up to 4% of salary, vested immediately.

## Learning budget
Every employee has a $1,500 annual learning budget for courses, books and conferences. Claims follow the expense process in FIN-001. The budget does not carry over.
"""),
("HR-009", "Working Hours and Overtime", "HR", "2023-05-01", "active", """
## Core hours
Core hours are 10:00 to 16:00 local time; outside them hours are flexible.

## Overtime
Non-exempt employees are paid 1.5x for approved overtime. Overtime must be pre-approved by the manager. Exempt employees receive no overtime pay.

## On-call
Engineers on the on-call rota receive a $150 weekly on-call allowance, and a day off in lieu if a P1 incident (IT-006) required more than 4 hours of work at night.
"""),
("HR-010", "Offboarding and Resignation", "HR", "2024-01-01", "active", """
## Notice period
The notice period is 30 days; for director level and above it is 60 days.

## Equipment and access
Company equipment must be returned within 5 business days of the last working day. System access is revoked on the last day as required by IT-004.

## Final pay
Unused annual leave up to 10 days is paid out in the final payroll. Learning budget and stipends are not refundable.
"""),
("FIN-001", "Expense Policy", "Finance", "2024-04-01", "active", """
## Daily limits
Meals: $60 per day domestic and $80 per day international. Hotels: $250 per night, or $350 per night in New York, San Francisco and London.

## Receipts and deadlines
A receipt is required for every expense above $25. Claims must be submitted within 30 days of the expense, otherwise they are rejected.

## Approval matrix
Total claim amount: up to $1,000 is approved by the line manager; from $1,000 to $5,000 by the department director; above $5,000 by the VP of the department. The same matrix is used for exceptions to the Travel Policy (FIN-002).

## Employee benefits claims
Learning budget (HR-008) and the home office stipend and internet allowance (HR-004) are claimed as expenses under the category "Employee support".
"""),
("FIN-002", "Travel Policy", "Finance", "2024-04-01", "active", """
## Booking
Book through the Acme Travel portal at least 14 days in advance. Economy class is required for flights shorter than 6 hours; premium economy is allowed for flights of 6 hours or longer.

## International travel
International trips need director approval before booking. Travel insurance is added automatically by the portal. Daily allowances follow FIN-001.

## Exceptions
Exceptions to this policy (late booking, business class) are approved using the approval matrix of FIN-001, based on the total trip cost.
"""),
("FIN-003", "International Tax and Payroll Compliance", "Finance", "2024-06-01", "active", """
## Remote work abroad
Working from a foreign country for more than 30 days in a calendar year can create a payroll and tax registration obligation for Acme. Finance must review every request for remote work abroad (see HR-004) before it is approved.

## Process
Submit the request form to Finance. The review takes 10 business days. Employees working abroad remain on the home-country payroll unless Finance states otherwise.
"""),
("FIN-004", "Procurement Policy", "Finance", "2024-01-01", "active", """
## Thresholds
Purchases above $5,000 need three competitive quotes. Purchases above $25,000 need approval from the Procurement Committee, which meets every second Tuesday.

## Vendor onboarding
New vendors must pass the security review described in IT-005 before the first purchase order is issued. Vendor gifts must be declared as per HR-007.
"""),
("FIN-005", "Corporate Card Policy", "Finance", "2023-11-01", "active", """
## Use
The corporate card has a monthly limit of $5,000 and is for business expenses only. Personal use is prohibited and recovered from payroll.

## Lost or stolen cards
Report a lost or stolen card to Finance within 24 hours. Expense reporting rules of FIN-001 apply to card transactions.
"""),
("IT-001", "Equipment Policy", "IT", "2024-01-01", "active", """
## Laptops
Laptops are refreshed every 3 years. Requests are made through the IT Service Desk.

## Loss or theft
Report a lost or stolen device to security@acme.example within 4 hours; this triggers the incident process in IT-006.

## Personal devices
Personal devices may only be used for work if enrolled in MDM as described in IT-003.
"""),
("IT-002", "Information Security Policy", "IT", "2024-02-01", "active", """
## Authentication
Passwords must have at least 14 characters. Multi-factor authentication (MFA) is mandatory for all company systems.

## Network
The corporate VPN is required on public networks and whenever working from abroad (see HR-004).

## Training and phishing
Annual security training is mandatory; new hires complete it within 7 days (HR-006). Suspicious emails are reported with the Phish Alert button.
"""),
("IT-003", "BYOD and Mobile Device Management", "IT", "2023-08-01", "active", """
## Enrollment
Personal phones and laptops must be enrolled in MDM before accessing company email or files. MDM enforces disk encryption and a screen lock after 5 minutes.

## Wipe
Acme may remotely wipe only the company container on a personal device. On offboarding (HR-010) the container is removed.
"""),
("IT-004", "Access Management Policy", "IT", "2024-01-01", "active", """
## Principle
Access follows least privilege. Access rights are reviewed every quarter by system owners.

## Joiners, movers, leavers
Access for leavers is removed within 24 hours of termination (see HR-010). Privileged access requires approval from the manager and the Security team.
"""),
("IT-005", "Vendor and Software Approval", "IT", "2024-05-01", "active", """
## New software
New SaaS tools need a security review, which takes 10 business days. Request it through the Service Desk.

## AI tools
Confidential or restricted data (IT-007) must never be entered into public AI tools. Only tools on the approved AI list may process internal data.

## Vendors
Vendors who process company data must pass this review before a purchase (FIN-004).
"""),
("IT-006", "Security Incident Response", "IT", "2024-01-01", "active", """
## Severity
Incidents are rated P1 (critical) to P4 (low). A P1 incident must be reported to security@acme.example within 1 hour of discovery.

## After the incident
A post-mortem is written within 5 business days. Lost devices (IT-001) are treated as at least P2.
"""),
("IT-007", "Data Classification and Retention", "IT", "2023-10-01", "active", """
## Classes
Data is classified as Public, Internal, Confidential or Restricted. Customer data and employee records are Confidential or higher.

## Retention
Financial records are kept 7 years; HR records 6 years after the end of employment; email 3 years.
"""),
("GEN-001", "Company Holidays 2025", "General", "2025-01-01", "active", """
## Public holidays
Acme observes 11 company holidays in 2025. These do not count against annual leave (HR-001).

## Winter shutdown
The office is closed from 24 December to 1 January. The shutdown days are paid company days off and also do not reduce vacation entitlement.
"""),
("GEN-002", "Workplace Health and Safety", "General", "2023-06-01", "active", """
## Emergencies
In an emergency call the building security desk on extension 100. First-aid kits are on every floor.

## Ergonomics
Employees may request an ergonomic assessment and a monitor, chair or desk through the Service Desk. Remote workers get the home office stipend (HR-004).
"""),
]

EMPLOYEES = [  # id, name, dept, location, hire_date, level, manager, leave_balance, sick_used
("E001", "Alice Johnson", "Engineering", "New York", "2019-03-11", "Senior", "E010", 12, 2),
("E002", "Bob Martinez", "Engineering", "Austin", "2023-09-04", "Mid", "E010", 20, 0),
("E003", "Carol Singh", "Finance", "London", "2021-01-18", "Senior", "E011", 9, 4),
("E004", "David Kim", "Sales", "San Francisco", "2024-08-26", "Junior", "E012", 24, 1),
("E005", "Eva Rossi", "HR", "Berlin", "2018-05-07", "Manager", "E013", 15, 6),
("E006", "Frank Oduya", "IT", "Austin", "2022-11-14", "Mid", "E014", 18, 3),
("E007", "Grace Lee", "Engineering", "Toronto", "2020-06-01", "Senior", "E010", 7, 8),
("E008", "Hiro Tanaka", "Sales", "New York", "2025-02-03", "Mid", "E012", 22, 0),
("E010", "Ines Duarte", "Engineering", "New York", "2016-04-04", "Director", "E015", 5, 1),
("E011", "Jamal Carter", "Finance", "New York", "2017-07-17", "Director", "E015", 11, 2),
("E012", "Kara Novak", "Sales", "San Francisco", "2019-10-21", "Director", "E015", 14, 0),
("E013", "Liam O'Brien", "HR", "London", "2015-02-09", "Director", "E015", 10, 5),
("E014", "Maya Patel", "IT", "Austin", "2018-09-24", "Manager", "E015", 16, 2),
("E015", "Noah Becker", "Executive", "New York", "2014-01-06", "VP", "", 8, 0),
]

def main():
    POL.mkdir(parents=True, exist_ok=True)
    for f in POL.glob("*.md"):
        f.unlink()
    for did, title, dept, eff, status, body in DOCS:
        text = f"---\ndoc_id: {did}\ntitle: {title}\ndepartment: {dept}\neffective_date: {eff}\nstatus: {status}\n---\n# {title}\n{body.strip()}\n"
        (POL / f"{did}.md").write_text(text, encoding="utf-8")
    db = ROOT / "data" / "employees.db"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    con.execute("""CREATE TABLE employees (employee_id TEXT PRIMARY KEY, name TEXT, department TEXT, location TEXT,
        hire_date TEXT, level TEXT, manager_id TEXT, leave_balance_days REAL, sick_days_used REAL)""")
    con.executemany("INSERT INTO employees VALUES (?,?,?,?,?,?,?,?,?)", EMPLOYEES)
    con.commit(); con.close()
    print(f"wrote {len(DOCS)} docs, {len(EMPLOYEES)} employees")

if __name__ == "__main__":
    main()

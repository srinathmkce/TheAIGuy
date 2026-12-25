"""Hand-written eval set (no LLM cost). kind: single | multihop | unanswerable | tool"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
Q = [
# single-hop
("single","How many vacation days does a full-time employee get per year?","24 paid vacation days per year (27 with 5+ years of service).",["HR-001"]),
("single","How many unused vacation days can I carry over and by when must I use them?","Up to 5 days, to be used by 31 March.",["HR-001"]),
("single","How many paid sick days do employees get?","10 paid sick days per calendar year.",["HR-002"]),
("single","After how many consecutive sick days do I need a doctor's note?","After 3 consecutive sick days.",["HR-002"]),
("single","How long is parental leave for the primary caregiver?","16 weeks fully paid.",["HR-003"]),
("single","How many days per week can I work remotely?","Up to 3 days per week.",["HR-004"]),
("single","How often are performance reviews held?","Twice per year, in June and December.",["HR-005"]),
("single","What is the daily meal limit for international travel?","$80 per day international.",["FIN-001"]),
("single","What is the hotel cap per night in London?","$350 per night in London.",["FIN-001"]),
("single","At what amount do I need a receipt for an expense?","Any expense above $25.",["FIN-001"]),
("single","How many days do I have to submit an expense claim?","Within 30 days of the expense.",["FIN-001"]),
("single","What is the minimum password length?","At least 14 characters.",["IT-002"]),
("single","How quickly must a P1 security incident be reported?","Within 1 hour of discovery.",["IT-006"]),
("single","How long does a security review of new SaaS software take?","10 business days.",["IT-005"]),
("single","How often are company laptops refreshed?","Every 3 years.",["IT-001"]),
("single","What is the notice period when resigning as a director?","60 days for director level and above.",["HR-010"]),
("single","How much does the company match on 401(k)?","Up to 4% of salary.",["HR-008"]),
("single","How much is the annual learning budget?","$1,500 per year.",["HR-008"]),
("single","How many company holidays are there in 2025?","11 company holidays.",["GEN-001"]),
("single","Within how many hours must I report a lost company laptop?","Within 4 hours to security@acme.example.",["IT-001"]),
("single","How many days of remote work per week were allowed under the 2022 remote policy?","2 days per week (superseded policy).",["HR-004-2022"]),
# multi-hop
("multihop","I want to work from Spain for 3 weeks. What approvals do I need and what must be in place on my laptop?","Manager approval and a Finance tax/payroll review (FIN-003, 10 business days), request 20 business days ahead; VPN required (IT-002).",["HR-004","FIN-003","IT-002"]),
("multihop","How long before I leave the country do I need to submit a remote-work-abroad request, and how long does Finance take to review it?","At least 20 business days in advance; Finance review takes 10 business days.",["HR-004","FIN-003"]),
("multihop","Who must approve an exception to the travel policy for a trip costing $3,200?","The department director (claims from $1,000 to $5,000 per the FIN-001 matrix, used for FIN-002 exceptions).",["FIN-002","FIN-001"]),
("multihop","I'm a new remote hire. How much stipend do I get and how do I claim it?","$500 one-time stipend and $40 monthly internet allowance, claimed as an expense under 'Employee support' within 30 days (FIN-001).",["HR-004","FIN-001"]),
("multihop","How do I claim my learning budget and what is the deadline for submitting the claim?","Submit as an expense (category Employee support) within 30 days; budget is $1,500.",["HR-008","FIN-001"]),
("multihop","If I lose my work laptop, how fast must I report it and how will security treat the incident?","Report within 4 hours; lost devices are treated as at least P2 incidents with a post-mortem within 5 business days.",["IT-001","IT-006"]),
("multihop","What happens to my access and my unused leave when I resign?","Access is removed within 24 hours of termination / on the last day; up to 10 days of unused leave are paid out.",["HR-010","IT-004","HR-001"]),
("multihop","I want to buy a $30,000 tool from a new vendor. What steps are required?","Three quotes (above $5,000), Procurement Committee approval (above $25,000), and the vendor must pass the IT security review (10 business days).",["FIN-004","IT-005"]),
("multihop","What do new hires have to complete within their first week and first month?","Security training within 7 days; benefits enrollment within 30 days.",["HR-006","IT-002","HR-008"]),
("multihop","Does the winter shutdown reduce my annual leave, and how many leave days do 5-year employees get?","No, shutdown days are paid days off that do not reduce vacation; employees with 5+ years get 27 days.",["GEN-001","HR-001"]),
("multihop","I'm on parental leave. Do I keep health insurance and how much of the premium does Acme pay?","Health insurance continues unchanged; Acme pays 80% of the employee premium and 50% for dependents.",["HR-003","HR-008"]),
("multihop","A vendor offered me a $150 gift. What should I do and where can I report concerns about it?","Declare gifts above $100 to Compliance; concerns can be reported to manager, HR or ethics@acme.example.",["HR-007","FIN-004"]),
# unanswerable
("unanswerable","What is the company's policy on pet insurance?","Not covered in the knowledge base.",[]),
("unanswerable","How much is the CEO's annual bonus?","Not covered in the knowledge base.",[]),
("unanswerable","What is the dress code for client meetings?","Not covered in the knowledge base.",[]),
("unanswerable","Does Acme offer a sabbatical after 10 years?","Not covered in the knowledge base.",[]),
("unanswerable","What is the stock option vesting schedule?","Not covered in the knowledge base.",[]),
# tool (needs employee context; user = employee_id)
("tool","How many vacation days do I have left?","Look up leave balance in the employee database for the user.",["HR-001"],"E001"),
("tool","Who is my manager and in which office do I work?","Employee database: manager and location of the user.",[],"E002"),
("tool","How many sick days have I used and how many remain?","Sick days used from DB; 10 allowed per year (HR-002).",["HR-002"],"E003"),
("tool","Am I entitled to 27 vacation days? Check my hire date.","Check hire date in DB; 5+ years of service gives 27 days.",["HR-001"],"E005"),
("tool","My laptop was stolen. Please open a ticket for the IT team.","Create a ticket via MCP ticket tool and mention the 4-hour reporting rule.",["IT-001"],"E006"),
("tool","Which department am I in and how many days of leave do I have left?","Employee database lookup for department and leave balance.",[],"E004"),
]
rows=[]
for i,q in enumerate(Q):
    kind,question,answer,docs=q[:4]; user=q[4] if len(q)>4 else None
    rows.append({"id":f"q{i+1:02d}","kind":kind,"question":question,"expected_answer":answer,"gold_docs":docs,"user_id":user})
out=ROOT/"data"/"eval"/"qa.jsonl"
out.write_text("\n".join(json.dumps(r) for r in rows)+"\n",encoding="utf-8")
print(len(rows),"questions")

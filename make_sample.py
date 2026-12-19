"""Generate sample_handbook.pdf, a handbook for a fictional company (pip install fpdf2)."""
from fpdf import FPDF

PAGES = {
    "Leave policy": "Full-time employees at Northwind Demo Ltd receive 24 days of paid annual leave each calendar year. Up to 5 unused days can be carried into the next year and must be used by 31 March. Leave requests of more than three days should be submitted at least two weeks in advance through the HR portal.\n\nEmployees also receive 10 days of paid sick leave a year. A medical certificate is required when an absence lasts longer than three consecutive days.\n\nParental leave is 26 weeks for the primary caregiver and 4 weeks for the secondary caregiver.",
    "Remote work": "Employees may work remotely up to three days a week with their manager's agreement. Core hours are 11:00 to 16:00, when everyone is expected to be available for meetings.\n\nThe company pays a one-time home office allowance of 15,000 rupees after the probation period ends. Probation lasts six months.",
    "Travel and expenses": "Business travel must be approved by a manager before booking. Economy class is used for all flights under six hours. The hotel limit is 6,000 rupees per night in metro cities and 4,000 rupees per night elsewhere.\n\nMeals are reimbursed up to 1,200 rupees a day with receipts. Expense claims must be submitted within 30 days of the trip and are paid with the next monthly salary.",
    "Information security": "All laptops must use full-disk encryption and lock automatically after five minutes. Passwords must be at least 14 characters long and multi-factor authentication is required for email and code repositories.\n\nA lost or stolen laptop must be reported to the security desk by phone within one hour, so that the device can be wiped remotely. Suspicious emails should be forwarded to the security desk and not opened.",
    "Learning and performance": "Each employee has a yearly learning budget of 40,000 rupees for courses, books and conferences. Unused learning budget does not carry over.\n\nPerformance reviews take place twice a year, in April and October. Salary changes are decided in the April review.",
}
pdf = FPDF()
for title, body in PAGES.items():
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 14, title, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 7, body)
pdf.output("sample_handbook.pdf")

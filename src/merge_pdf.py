from pypdf import PdfWriter

files = ["1_overview.pdf", "2_eda.pdf", "3_tests.pdf",
         "4_models.pdf", "5_ai.pdf", "6_conclusions.pdf"]
writer = PdfWriter()
for f in files:
    writer.append("report/" + f)
writer.write("report/lean_mass_report.pdf")
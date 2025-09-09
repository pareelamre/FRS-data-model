import os
from win32com.client import Dispatch
base = os.path.abspath('FRS_Report_0_60.docx')
pdf = os.path.splitext(base)[0] + '.pdf'
word = Dispatch('Word.Application')
word.Visible = False
try:
    doc = word.Documents.Open(base)
    doc.ExportAsFixedFormat(OutputFileName=pdf, ExportFormat=17)
    doc.Close(False)
finally:
    word.Quit()
print('Wrote', pdf)

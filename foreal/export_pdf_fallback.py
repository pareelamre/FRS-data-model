import os
from win32com.client import Dispatch
base = os.path.abspath('FRS_Report_0_60.docx')
pdf = os.path.splitext(base)[0] + '.pdf'
alt_pdf = os.path.splitext(base)[0] + '_v2.pdf'
word = Dispatch('Word.Application')
word.Visible = False
try:
    doc = word.Documents.Open(base, ReadOnly=False)
    try:
        doc.ExportAsFixedFormat(OutputFileName=pdf, ExportFormat=17)
    except Exception:
        tmp = os.path.splitext(base)[0] + '_tmp.docx'
        doc.SaveAs2(tmp, FileFormat=16)
        doc.Close(False)
        doc2 = word.Documents.Open(tmp)
        doc2.ExportAsFixedFormat(OutputFileName=alt_pdf, ExportFormat=17)
        doc2.Close(False)
        if os.path.exists(tmp):
            os.remove(tmp)
    else:
        doc.Close(False)
finally:
    word.Quit()
print('Export complete.')

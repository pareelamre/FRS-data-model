import csv
import json
from pathlib import Path
from statistics import mean

DATA_PATH = Path('rationale_analysis_output/complete_analysis_dataset.csv')
REPORT_DIR = Path('reports')


def read_columns(path):
    word_count = []
    sentence_count = []
    conditional_count = []
    confidence_markers = []
    flesch_reading_ease = []
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                word_count.append(float(row['word_count']))
                sentence_count.append(float(row['sentence_count']))
                conditional_count.append(float(row['conditional_count']))
                confidence_markers.append(row['has_confidence_markers'].lower() == 'true')
                flesch_reading_ease.append(float(row['flesch_reading_ease']))
            except (KeyError, ValueError):
                continue
    return word_count, sentence_count, conditional_count, confidence_markers, flesch_reading_ease


def write_simple_pdf(path, lines):
    content = ['BT /F1 12 Tf 50 750 Td']
    for i, line in enumerate(lines):
        safe = line.replace('(', '\\(').replace(')', '\\)')
        content.append(f'({safe}) Tj')
        if i != len(lines) - 1:
            content.append('T*')
    content.append('ET')
    stream = '\n'.join(content)
    stream_bytes = stream.encode('latin-1')
    length = len(stream_bytes)
    objects = []
    objects.append('%PDF-1.1\n')
    obj_positions = []
    def add_object(obj):
        obj_positions.append(sum(len(o) for o in objects))
        objects.append(obj)
    add_object('1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n')
    add_object('2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n')
    add_object('3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n')
    add_object(f'4 0 obj << /Length {length} >> stream\n{stream}\nendstream endobj\n')
    add_object('5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n')
    xref_pos = sum(len(o) for o in objects)
    xref = 'xref\n0 6\n0000000000 65535 f \n'
    for pos in obj_positions:
        xref += f'{pos:010d} 00000 n \n'
    trailer = f'trailer << /Size 6 /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF'
    pdf_data = ''.join(objects) + xref + trailer
    path.write_bytes(pdf_data.encode('latin-1'))


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    wc, sc, cc, cm, fre = read_columns(DATA_PATH)
    total = len(wc)
    stats = {
        'total_rationales': total,
        'avg_word_count': mean(wc) if wc else 0,
        'avg_sentence_count': mean(sc) if sc else 0,
        'avg_conditional_count': mean(cc) if cc else 0,
        'confidence_marker_ratio': sum(cm) / len(cm) if cm else 0,
        'avg_flesch_reading_ease': mean(fre) if fre else 0,
    }

    with open(REPORT_DIR / 'rationale_stats.json', 'w') as f:
        json.dump(stats, f, indent=2)

    report_md = f"""# LLM Rationale Analysis Report

## Dataset Summary
- Total rationales: {stats['total_rationales']}
- Average word count: {stats['avg_word_count']:.2f}
- Average sentence count: {stats['avg_sentence_count']:.2f}
- Average conditional count: {stats['avg_conditional_count']:.2f}
- Entries with confidence markers: {stats['confidence_marker_ratio']:.2%}
- Average Flesch reading ease: {stats['avg_flesch_reading_ease']:.2f}
"""
    (REPORT_DIR / 'rationale_analysis_report.md').write_text(report_md)

    pdf_lines = [
        'LLM Rationale Analysis Report',
        '',
        f"Total rationales: {stats['total_rationales']}",
        f"Average word count: {stats['avg_word_count']:.2f}",
        f"Average sentence count: {stats['avg_sentence_count']:.2f}",
        f"Average conditional count: {stats['avg_conditional_count']:.2f}",
        f"Entries with confidence markers: {stats['confidence_marker_ratio']:.2%}",
        f"Average Flesch reading ease: {stats['avg_flesch_reading_ease']:.2f}",
    ]
    write_simple_pdf(REPORT_DIR / 'rationale_analysis_report.pdf', pdf_lines)
    print('Report written to', REPORT_DIR / 'rationale_analysis_report.pdf')


if __name__ == '__main__':
    main()

import json
from pathlib import Path
from statistics import mean

DATASET_PATH = Path('forecasting_qa_news.json')
LLAMA_PATH = Path('Models/Llama-4-Scout-17B-16E-Instruct/forecasting_qa_llama4.json')
DEEPSEEK_PATH = Path('Models/DeepSeek-R1/forecasting_qa_deepseek.json')
OUTPUT_DIR = Path('reports')
FIG_DIR = OUTPUT_DIR / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
with DATASET_PATH.open() as f:
    dataset = json.load(f)

question_lengths = [len(item['question']) for item in dataset]
num_news_articles = [len(item.get('news_articles', [])) for item in dataset]
article_lengths = [len(art.get('text', '').split()) for item in dataset for art in item.get('news_articles', [])]
answers = [item['answer'].lower() for item in dataset]
answer_counts = {ans: answers.count(ans) for ans in set(answers)}

dataset_stats = {
    'num_questions': len(dataset),
    'answer_counts': answer_counts,
    'avg_question_length_chars': mean(question_lengths),
    'avg_article_length_words': mean(article_lengths),
    'avg_articles_per_question': mean(num_news_articles),
}

with (OUTPUT_DIR / 'dataset_stats.json').open('w') as f:
    json.dump(dataset_stats, f, indent=2)


def save_bar_svg(path: Path, labels, values, title):
    width = 80 * len(labels)
    height = 300
    max_height = 200
    max_val = max(values) or 1
    bar_width = 40
    spacing = 20
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">']
    svg.append(f'<text x="{width/2}" y="20" text-anchor="middle" font-size="16">{title}</text>')
    for i, (label, val) in enumerate(zip(labels, values)):
        bar_h = val / max_val * max_height
        x = spacing + i * (bar_width + spacing)
        y = height - bar_h - 40
        svg.append(f'<rect x="{x}" y="{y}" width="{bar_width}" height="{bar_h}" fill="steelblue" />')
        svg.append(f'<text x="{x + bar_width / 2}" y="{height - 20}" text-anchor="middle" font-size="12">{label}</text>')
        svg.append(f'<text x="{x + bar_width / 2}" y="{y - 5}" text-anchor="middle" font-size="12">{val:.2f}</text>')
    svg.append('</svg>')
    path.write_text('\n'.join(svg))

save_bar_svg(FIG_DIR / 'answer_distribution.svg', list(answer_counts.keys()), [answer_counts[k] for k in answer_counts], 'Answer Distribution')


def load_predictions(path: Path):
    with path.open() as f:
        raw = json.load(f)
    res = []
    for item in raw:
        raw_ans = item['prediction']['answer']
        if isinstance(raw_ans, str):
            pred_ans = raw_ans.strip().lower()
            if pred_ans.startswith('yes'):
                pred = 'yes'
            elif pred_ans.startswith('no'):
                pred = 'no'
            else:
                continue
        elif isinstance(raw_ans, bool):
            pred = 'yes' if raw_ans else 'no'
        else:
            continue
        res.append({'ground_truth': item['ground_truth'].lower(), 'prediction': pred})
    return res


def compute_metrics(results):
    tp = sum(1 for r in results if r['ground_truth'] == 'yes' and r['prediction'] == 'yes')
    tn = sum(1 for r in results if r['ground_truth'] == 'no' and r['prediction'] == 'no')
    fp = sum(1 for r in results if r['ground_truth'] == 'no' and r['prediction'] == 'yes')
    fn = sum(1 for r in results if r['ground_truth'] == 'yes' and r['prediction'] == 'no')
    n = tp + tn + fp + fn
    accuracy = (tp + tn) / n if n else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1, 'n': n}

metrics = {}
for name, path in [('Llama-4-Scout-17B', LLAMA_PATH), ('DeepSeek-R1', DEEPSEEK_PATH)]:
    res = load_predictions(path)
    metrics[name] = compute_metrics(res)

with (OUTPUT_DIR / 'model_metrics.json').open('w') as f:
    json.dump(metrics, f, indent=2)


def save_grouped_bar_svg(path: Path, labels, series, series_names, title):
    group_width = 60 * len(series)
    width = 80 * len(labels)
    height = 300
    max_height = 200
    max_val = max(max(vals) for vals in series) or 1
    bar_width = 40
    group_spacing = 20
    colors = ['steelblue', 'orange', 'green', 'purple']
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">']
    svg.append(f'<text x="{width/2}" y="20" text-anchor="middle" font-size="16">{title}</text>')
    for i, label in enumerate(labels):
        group_x = group_spacing + i * (group_width + group_spacing)
        svg.append(f'<text x="{group_x + group_width / 2}" y="{height - 20}" text-anchor="middle" font-size="12">{label}</text>')
        for j, vals in enumerate(series):
            val = vals[i]
            bar_h = val / max_val * max_height
            x = group_x + j * bar_width
            y = height - bar_h - 40
            color = colors[j % len(colors)]
            svg.append(f'<rect x="{x}" y="{y}" width="{bar_width}" height="{bar_h}" fill="{color}" />')
            svg.append(f'<text x="{x + bar_width / 2}" y="{y - 5}" text-anchor="middle" font-size="10">{val:.2f}</text>')
    for j, name in enumerate(series_names):
        y = 30 + j * 15
        color = colors[j % len(colors)]
        svg.append(f'<rect x="{width - 120}" y="{y}" width="10" height="10" fill="{color}" />')
        svg.append(f'<text x="{width - 105}" y="{y + 10}" font-size="12">{name}</text>')
    svg.append('</svg>')
    path.write_text('\n'.join(svg))

labels = ['Accuracy', 'Precision', 'Recall', 'F1']
series = [[metrics[m][k] for k in ['accuracy', 'precision', 'recall', 'f1']] for m in metrics]
series_names = list(metrics.keys())
save_grouped_bar_svg(FIG_DIR / 'model_performance.svg', labels, series, series_names, 'Model Performance')

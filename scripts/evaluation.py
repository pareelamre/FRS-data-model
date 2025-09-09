import json
import os
import matplotlib.pyplot as plt
import numpy as np

from hinteval.cores import Instance

from hinteval.evaluation.relevance import Rouge
from hinteval.evaluation.readability import MachineLearningBased
from hinteval.evaluation.convergence import LlmBased
from hinteval.evaluation.familiarity import Wikipedia
from hinteval.evaluation.answer_leakage import ContextualEmbeddings

# === Step 1: Load your JSON dataset ===
with open("Models/DeepSeek-R1/forecasting_qa_deepseek.json", encoding="utf-8") as f:
    raw = json.load(f)

# === Step 2: Map each entry into HintEval-compatible format ===
instances = []
for entry in raw:
    q_str    = entry["question"]
    a_list   = [ entry["ground_truth"] ]              # list of answer strings
    hints_r  = entry.get("rationale", {})             # dict of rationale fields
    # flatten rationale into list of hint-strings
    h_list   = [ f"{k}: {v}" for k,v in hints_r.items() ] or [""]

    inst = Instance.from_strings(
        question = q_str,
        answers  = a_list,
        hints    = h_list
    )
    instances.append(inst)

# === Step 4: Define your evaluators ===
metrics = [
    Rouge("rougeL", enable_tqdm=True),
    MachineLearningBased("random_forest", enable_tqdm=True),
    LlmBased("llama-3-70b", together_ai_api_key=os.getenv("TOGETHER_API_KEY", ""), enable_tqdm=True),
    Wikipedia(enable_tqdm=True),
    ContextualEmbeddings(enable_tqdm=True),
]

# === Step 5: Run them and collect the main score ===
results = {}
for metric in metrics:
    metric_key = metric.__class__.__name__
    print(f">>> Running {metric_key}")
    metric.evaluate(instances)
    out = metric.get_results()
    # pick F1 if present, else accuracy, else first numeric
    score = out.get("f1") or out.get("accuracy") or next(
        (v for v in out.values() if isinstance(v, (int, float))), 0.0
    )
    results[metric_key] = score

# Prepare data for plotting
names  = list(results.keys())
scores = list(results.values())

# --- Visualization 1: Vertical bar chart ---
plt.figure(figsize=(10,5))
bars = plt.bar(names, scores, color="cornflowerblue")
plt.ylim(0,1)
plt.title("Rationale Evaluation: Metric Scores")
plt.ylabel("Score")
plt.xticks(rotation=45, ha="right")
# annotate each bar
for bar, val in zip(bars, scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.02,
             f"{val:.2f}", ha="center")
plt.tight_layout()
plt.show()

# --- Visualization 2: Horizontal bar chart ---
plt.figure(figsize=(8,4))
bars = plt.barh(names, scores, color="seagreen")
plt.xlim(0,1)
plt.title("Rationale Evaluation: Metric Scores (Horizontal)")
plt.xlabel("Score")
# annotate
for bar, val in zip(bars, scores):
    plt.text(bar.get_width()+0.02, bar.get_y()+bar.get_height()/2,
             f"{val:.2f}", va="center")
plt.tight_layout()
plt.show()

# --- Visualization 3: Radar (Spider) chart ---
N = len(names)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
# close the loop
scores_loop = scores + scores[:1]
angles_loop = angles + angles[:1]

fig, ax = plt.subplots(figsize=(6,6), subplot_kw=dict(polar=True))
ax.plot(angles_loop, scores_loop, linewidth=2, linestyle='solid')
ax.fill(angles_loop, scores_loop, alpha=0.25)
ax.set_thetagrids(np.degrees(angles), names)
ax.set_ylim(0,1)
ax.set_title("Rationale Evaluation Profile (Radar)", y=1.1)
plt.tight_layout()
plt.show()

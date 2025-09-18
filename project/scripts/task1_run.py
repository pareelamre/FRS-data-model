import sys
from pathlib import Path

# Add the project directory to the Python path
project_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_dir))

from src.data_io import load_questions
from src.runner import run_variant, call_model_fn
from src.evals import base_metrics, brier_score, mcnemar_pvalue
from src.rationale_scores import attach_features, usefulness_proxy_0_5
from src.analyze import summarize, plot_confusions, boxplot_features
import json
import pandas as pd

IN = "../forecasting_qa_news_after_2024_filtered.json"
OUT_BASE = "runs/deepseek_r1_baseline_filtered.jsonl"
OUT_RES = "runs/deepseek_r1_resolution_alignment_filtered.jsonl"

def main():
    dfq = load_questions(IN)

    # Run both variants
    df_base = run_variant(dfq, "baseline")
    df_res = run_variant(dfq, "resolution_alignment")

    # Save raw runs
    df_base.to_json(OUT_BASE, lines=True, orient="records", force_ascii=False)
    df_res.to_json(OUT_RES, lines=True, orient="records", force_ascii=False)

    # Merge & features
    df_all = pd.concat([df_base, df_res], ignore_index=True)
    
    # Merge with ground truth data
    df_all = df_all.merge(dfq[['question_id', 'y_true']], on='question_id', how='left')
    
    # Convert predicted answers to binary
    df_all['y_pred'] = df_all['predicted_answer'].map({'yes': 1, 'no': 0})
    
    df_all = attach_features(df_all)
    df_all["usefulness_proxy_0_5"] = df_all.apply(usefulness_proxy_0_5, axis=1)

    # Metrics & stats
    summary = summarize(df_all)

    # Plots
    plot_confusions(df_all, outdir="figs")
    boxplot_features(df_all, ["temporal_hits", "conditional_hits"], outdir="figs")

    # Report JSON
    Path("reports").mkdir(exist_ok=True)
    report = {
        "tableA": summary["tableA"].to_dict(orient="records"),
        "tableB": summary["tableB"].to_dict(orient="records")
    }
    Path("reports/task1_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("OK")

if __name__ == "__main__":
    main()

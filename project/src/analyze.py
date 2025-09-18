import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
from sklearn.metrics import confusion_matrix
from .evals import base_metrics, brier_score, mcnemar_pvalue

def summarize(df_all):
    """Summarize metrics and generate plots."""
    tableA = base_metrics(df_all)
    briers = df_all.groupby("prompt_variant").apply(brier_score).reset_index(name="brier")
    tableA = tableA.merge(briers, left_on="name", right_on="prompt_variant", how="left").drop(columns=["prompt_variant"]).rename(columns={"name": "variant"})

    pval = mcnemar_pvalue(df_all)
    tableB = pd.DataFrame([{"comparison": "resolution_alignment vs baseline", "mcnemar_p": pval}])

    return {"tableA": tableA, "tableB": tableB}

def plot_confusions(df_all, outdir):
    """Plot confusion matrices."""
    for variant, group in df_all.groupby("prompt_variant"):
        cm = confusion_matrix(group['y_true'], group['y_pred'])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Confusion Matrix: {variant}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.savefig(f"{outdir}/confusion_{variant}.png")
        plt.close()

def boxplot_features(df_all, features, outdir):
    """Generate boxplots for rationale features."""
    for feature in features:
        sns.boxplot(data=df_all, x="prompt_variant", y=feature)
        plt.title(f"{feature} by Prompt Variant")
        plt.savefig(f"{outdir}/boxplot_{feature}.png")
        plt.close()

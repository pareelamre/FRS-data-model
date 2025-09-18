import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from statsmodels.stats.contingency_tables import mcnemar
import numpy as np

def base_metrics(df: pd.DataFrame, by: str = "prompt_variant") -> pd.DataFrame:
    """Calculate basic metrics like accuracy, precision, recall, and F1."""
    metrics = []
    for variant, group in df.groupby(by):
        y_true = group['y_true']
        y_pred = group['y_pred']
        metrics.append({
            "name": variant,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "TP": np.sum((y_true == 1) & (y_pred == 1)),
            "FP": np.sum((y_true == 0) & (y_pred == 1)),
            "FN": np.sum((y_true == 1) & (y_pred == 0)),
            "TN": np.sum((y_true == 0) & (y_pred == 0)),
            "n": len(y_true)
        })
    return pd.DataFrame(metrics)

def brier_score(df: pd.DataFrame) -> float:
    """Calculate the Brier score."""
    return np.mean((df['y_true'] - df['confidence']) ** 2)

def mcnemar_pvalue(df_all: pd.DataFrame) -> float:
    """Calculate McNemar's test p-value for comparing two prompt variants."""
    # Get predictions for each variant
    baseline = df_all[df_all['prompt_variant'] == 'baseline'].sort_values('question_id')
    resolution = df_all[df_all['prompt_variant'] == 'resolution_alignment'].sort_values('question_id')
    
    # Ensure same questions are being compared
    common_ids = set(baseline['question_id']) & set(resolution['question_id'])
    baseline = baseline[baseline['question_id'].isin(common_ids)].sort_values('question_id')
    resolution = resolution[resolution['question_id'].isin(common_ids)].sort_values('question_id')
    
    # Create contingency table for McNemar test
    baseline_correct = (baseline['y_pred'] == baseline['y_true']).astype(int)
    resolution_correct = (resolution['y_pred'] == resolution['y_true']).astype(int)
    
    # McNemar table: [both_correct, baseline_only, resolution_only, both_wrong]
    both_correct = np.sum((baseline_correct == 1) & (resolution_correct == 1))
    baseline_only = np.sum((baseline_correct == 1) & (resolution_correct == 0))
    resolution_only = np.sum((baseline_correct == 0) & (resolution_correct == 1))
    both_wrong = np.sum((baseline_correct == 0) & (resolution_correct == 0))
    
    # Create 2x2 contingency table for McNemar
    contingency_table = np.array([[both_correct, baseline_only], 
                                  [resolution_only, both_wrong]])
    
    result = mcnemar(contingency_table, exact=True)
    return result.pvalue

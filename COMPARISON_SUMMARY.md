# Baseline vs Genre Analysis - Comprehensive Comparison

## 📊 Executive Summary Table

| **Metric** | **Baseline Approach** | **Genre Analysis** | **Difference** |
|------------|----------------------|-------------------|----------------|
| **Total Questions** | 208 | 208 | - |
| **Overall Accuracy** | 94.7% | 83.7% | -11.1pp |
| **Mean Confidence** | 0.784 | 0.386 | -0.398 |
| **Agreement Rate** | - | 85.1% | - |
| **Disagreement Cases** | - | 31 | - |

## 🎭 Performance by Reasoning Genre

| **Genre** | **Count** | **Baseline Accuracy** | **Genre Accuracy** | **Difference** | **Agreement Rate** |
|-----------|-----------|----------------------|-------------------|----------------|--------------------|
| **Past Trend** | 102 (49.0%) | 93.1% | 82.4% | -10.8pp | 85.3% |
| **Speculation** | 72 (34.6%) | 95.8% | 86.1% | -9.7pp | 84.7% |
| **Expert Forecast** | 18 (8.7%) | 100.0% | 94.4% | -5.6pp | 94.4% |
| **Stated Plan** | 16 (7.7%) | 93.8% | 68.8% | -25.0pp | 75.0% |

## ⚔️ Disagreement Analysis

| **Outcome Type** | **Count** | **Percentage** |
|------------------|-----------|----------------|
| **Baseline Wins** | 27 | 87.1% |
| **Genre Wins** | 4 | 12.9% |
| **Total Disagreements** | 31 | 14.9% of all cases |

### Disagreements by Genre Category

| **Genre** | **Baseline Wins** | **Genre Wins** | **Total** |
|-----------|-------------------|----------------|-----------|
| **Past Trend** | 13 | 2 | 15 |
| **Speculation** | 9 | 2 | 11 |
| **Stated Plan** | 4 | 0 | 4 |
| **Expert Forecast** | 1 | 0 | 1 |

## 📈 Confidence vs Accuracy Analysis

### Baseline Approach
| **Confidence Range** | **Count** | **Accuracy** |
|---------------------|-----------|--------------|
| High (0.8-1.0) | 106 | 100.0% |
| Medium (0.6-0.8) | 101 | 89.1% |
| Low (0.0-0.6) | 1 | 100.0% |

### Genre Analysis
| **Confidence Range** | **Count** | **Accuracy** |
|---------------------|-----------|--------------|
| High (0.8-1.0) | 48 | 89.6% |
| Medium (0.6-0.8) | 52 | 84.6% |
| Low (0.0-0.6) | 108 | 80.6% |

## 🔍 Key Insights

### 1. **Overall Performance**
- **Baseline approach significantly outperforms** genre analysis (94.7% vs 83.7%)
- **11.1 percentage point accuracy difference** favoring baseline
- High agreement rate (85.1%) suggests both approaches often reach similar conclusions

### 2. **Genre-Specific Patterns**
- **Expert Forecast** questions show smallest performance gap (-5.6pp)
- **Stated Plan** questions show largest performance gap (-25.0pp)
- **Past Trend** questions are most common (49% of dataset)
- **Speculation** questions perform well in both approaches

### 3. **Confidence Patterns**
- **Baseline approach** shows higher overall confidence (0.784 vs 0.386)
- **Genre analysis** has many low-confidence predictions (108 out of 208)
- **Higher confidence correlates with higher accuracy** in both approaches

### 4. **Disagreement Analysis**
- When approaches disagree, **baseline wins 87.1% of the time**
- **Past trend** and **speculation** questions generate most disagreements
- Only **4 cases** where genre analysis was correct and baseline was wrong

### 5. **Methodological Implications**
- **Baseline approach** appears more robust across question types
- **Genre classification** may introduce cognitive overhead reducing performance
- **Structured reasoning prompts** don't necessarily improve accuracy
- **Expert forecast** questions benefit most from genre-aware reasoning

## 📁 Generated Files
- `summary_comparison.csv` - Overall metrics
- `genre_breakdown.csv` - Performance by reasoning type
- `disagreement_analysis.csv` - Cases where approaches differ
- `confidence_analysis.csv` - Confidence vs accuracy patterns
- `full_comparison_data.csv` - Complete aligned dataset
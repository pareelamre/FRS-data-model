# Forecasting QA News Evaluation Report

## Dataset Features
- Total questions: 614
- Answer distribution: 223 yes / 391 no
- Average question length: 80.8 characters
- Average article length: 1353.9 words
- Average news articles per question: 3.92

![Answer Distribution](figures/answer_distribution.svg)

## Analysis Method
1. **Feature Extraction**: Parsed `forecasting_qa_news.json` to compute question and article statistics and answer counts.
2. **Prediction Filtering**: Loaded model outputs; retained entries whose predicted answer began with "yes" or "no" or boolean equivalents.
3. **Metric Computation**: Calculated accuracy, precision, recall, and F1 using manual implementations of classification formulas.

## Evaluation Metrics
| Model | Accuracy | Precision | Recall | F1 | N |
|-------|---------:|----------:|-------:|---:|--:|
| Llama-4-Scout-17B | 0.836 | 0.609 | 0.824 | 0.700 | 73 |
| DeepSeek-R1 | 0.948 | 0.840 | 1.000 | 0.913 | 77 |

![Model Performance](figures/model_performance.svg)

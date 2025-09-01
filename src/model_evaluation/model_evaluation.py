#!/usr/bin/env python3
"""
Model Evaluation Framework for Forecasting Analysis
Implements comprehensive evaluation across multiple models with various metrics.

Task 3.1: Run forecasts across multiple models
Task 3.2: Collect accuracy, precision, recall, F1, and rationale-level scores
Task 3.3: Implement LLM-as-judge scoring and feature-based aggregation
Task 3.4: Compute correlations between human-like LLM scores and automatic metrics
"""

import os
import json
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import logging
from datetime import datetime
from pathlib import Path
import asyncio
import aiohttp
from dataclasses import dataclass
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from scipy.stats import pearsonr, spearmanr
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import re

# Import our existing modules
from ..prompt_engineering import PromptEngineer
from ..prompt_engineering import ResponseValidator

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class ModelConfig:
    """Configuration for a specific model."""
    name: str
    api_endpoint: str
    api_key: str
    model_id: str
    max_tokens: int = 1000
    temperature: float = 0.1
    timeout: int = 30

@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics."""
    accuracy: float
    precision: float
    recall: float
    f1: float
    usefulness_score: float
    helpfulness_score: float
    correspondence_score: float
    response_rate: float
    avg_response_length: float
    json_compliance_rate: float

class ModelEvaluator:
    """Comprehensive model evaluation framework."""
    
    def __init__(self, output_dir: str = "datasets", models_dir: str = "Models"):
        self.output_dir = Path(output_dir)
        self.models_dir = Path(models_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.prompt_engineer = PromptEngineer()
        self.response_validator = ResponseValidator()
        
        # Model configurations
        self.model_configs = self._load_model_configs()
        
        # LLM-as-judge configuration
        self.judge_model_config = ModelConfig(
            name="judge_llama",
            api_endpoint="https://api.together.xyz/v1/chat/completions",
            api_key=os.getenv("TOGETHER_API_KEY", ""),
            model_id="meta-llama/Llama-3-70b-chat-hf",
            temperature=0.1
        )
        
        # Results storage
        self.evaluation_results = {}
        self.correlation_results = {}
    
    def _load_model_configs(self) -> Dict[str, ModelConfig]:
        """Load model configurations."""
        configs = {
            "deepseek_r1": ModelConfig(
                name="DeepSeek-R1",
                api_endpoint="https://api.deepseek.com/v1/chat/completions",
                api_key=os.getenv("DEEPSEEK_API_KEY", ""),
                model_id="deepseek-r1"
            ),
            "llama_3_3": ModelConfig(
                name="Llama-3.3-70B-Instruct",
                api_endpoint="https://api.together.xyz/v1/chat/completions", 
                api_key=os.getenv("TOGETHER_API_KEY", ""),
                model_id="meta-llama/Llama-3.3-70B-Instruct"
            ),
            "llama_4": ModelConfig(
                name="Llama-4-Scout-17B-16E-Instruct",
                api_endpoint="https://api.together.xyz/v1/chat/completions",
                api_key=os.getenv("TOGETHER_API_KEY", ""),
                model_id="meta-llama/Llama-4-Scout-17B-16E-Instruct"
            ),
            "gpt_4": ModelConfig(
                name="GPT-4",
                api_endpoint="https://api.openai.com/v1/chat/completions",
                api_key=os.getenv("OPENAI_API_KEY", ""),
                model_id="gpt-4"
            )
        }
        return configs
    
    async def run_single_prediction(self, session: aiohttp.ClientSession, 
                                   model_config: ModelConfig, prompt: str) -> Dict[str, Any]:
        """Run a single prediction with a model."""
        headers = {
            "Authorization": f"Bearer {model_config.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": model_config.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": model_config.max_tokens,
            "temperature": model_config.temperature
        }
        
        try:
            async with session.post(
                model_config.api_endpoint,
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=model_config.timeout)
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    content = result["choices"][0]["message"]["content"]
                    return {
                        "success": True,
                        "response": content,
                        "model": model_config.name,
                        "error": None
                    }
                else:
                    error_text = await response.text()
                    return {
                        "success": False,
                        "response": None,
                        "model": model_config.name,
                        "error": f"HTTP {response.status}: {error_text}"
                    }
                    
        except Exception as e:
            return {
                "success": False,
                "response": None,
                "model": model_config.name,
                "error": str(e)
            }
    
    async def run_model_evaluation(self, model_key: str, 
                                  dataset_df: pd.DataFrame,
                                  template_name: str = "json_components",
                                  sample_size: Optional[int] = None) -> Dict[str, Any]:
        """Run evaluation for a specific model."""
        
        if model_key not in self.model_configs:
            raise ValueError(f"Model {model_key} not configured")
        
        model_config = self.model_configs[model_key]
        logger.info(f"Starting evaluation for {model_config.name}")
        
        # Sample dataset if requested
        if sample_size and len(dataset_df) > sample_size:
            eval_df = dataset_df.sample(n=sample_size, random_state=42)
        else:
            eval_df = dataset_df.copy()
        
        # Generate prompts
        logger.info("Generating prompts...")
        prompts = []
        for _, row in eval_df.iterrows():
            try:
                prompt = self.prompt_engineer.generate_prompt(
                    template_name=template_name,
                    question=row['question'],
                    background=row.get('background', ''),
                    news=row.get('news', ''),
                    resolution=row.get('resolution', '')
                )
                prompts.append(prompt)
            except Exception as e:
                logger.warning(f"Error generating prompt for row {row.name}: {e}")
                prompts.append("")
        
        # Run predictions
        logger.info(f"Running {len(prompts)} predictions...")
        responses = []
        
        async with aiohttp.ClientSession() as session:
            tasks = [
                self.run_single_prediction(session, model_config, prompt)
                for prompt in prompts
            ]
            
            # Process in batches to avoid overwhelming APIs
            batch_size = 10
            for i in tqdm(range(0, len(tasks), batch_size), desc=f"Processing {model_config.name}"):
                batch = tasks[i:i + batch_size]
                batch_results = await asyncio.gather(*batch, return_exceptions=True)
                responses.extend(batch_results)
                
                # Small delay between batches
                await asyncio.sleep(1)
        
        # Create results DataFrame
        results_df = eval_df.copy()
        results_df['model'] = model_config.name
        results_df['template_name'] = template_name
        results_df['prompt'] = prompts
        
        # Process responses
        response_data = []
        for i, response in enumerate(responses):
            if isinstance(response, Exception):
                response_data.append({
                    'success': False,
                    'response': None,
                    'error': str(response)
                })
            else:
                response_data.append(response)
        
        # Add response data to DataFrame
        for col in ['success', 'response', 'error']:
            results_df[col] = [r.get(col) for r in response_data]
        
        # Validate responses
        logger.info("Validating responses...")
        processed_df = self.response_validator.process_responses(
            results_df[results_df['success'] == True].copy()
        )
        
        # Calculate metrics
        metrics = self._calculate_metrics(processed_df, eval_df)
        
        # Save results
        output_file = self.output_dir / f"{model_key}_evaluation_results.csv"
        results_df.to_csv(output_file, index=False)
        logger.info(f"Results saved to {output_file}")
        
        return {
            'model': model_config.name,
            'metrics': metrics,
            'results_df': results_df,
            'processed_df': processed_df,
            'output_file': str(output_file)
        }
    
    def _calculate_metrics(self, processed_df: pd.DataFrame, 
                          ground_truth_df: pd.DataFrame) -> EvaluationMetrics:
        """Calculate evaluation metrics."""
        
        # Basic response metrics
        total_responses = len(processed_df)
        successful_responses = processed_df['is_valid'].sum()
        response_rate = successful_responses / total_responses if total_responses > 0 else 0
        
        # JSON compliance
        json_compliant = processed_df['is_valid'].sum()
        json_compliance_rate = json_compliant / total_responses if total_responses > 0 else 0
        
        # Response length
        valid_responses = processed_df[processed_df['extracted_answer'].notna()]
        avg_response_length = valid_responses['response'].str.len().mean() if len(valid_responses) > 0 else 0
        
        # For accuracy calculation, we need ground truth answers
        # This is a simplified version - you may need to adapt based on your ground truth format
        accuracy = precision = recall = f1 = 0.0
        
        if len(valid_responses) > 0 and 'answer' in ground_truth_df.columns:
            # Extract binary predictions (yes/no)
            predictions = []
            ground_truth = []
            
            for idx, row in valid_responses.iterrows():
                pred_answer = str(row.get('extracted_answer', '')).lower().strip()
                true_answer = str(ground_truth_df.loc[row.get('original_index', idx), 'answer']).lower().strip()
                
                # Convert to binary
                pred_binary = 1 if pred_answer in ['yes', 'true', '1'] else 0
                true_binary = 1 if true_answer in ['yes', 'true', '1'] else 0
                
                predictions.append(pred_binary)
                ground_truth.append(true_binary)
            
            if len(predictions) > 0:
                accuracy = accuracy_score(ground_truth, predictions)
                precision, recall, f1, _ = precision_recall_fscore_support(
                    ground_truth, predictions, average='binary'
                )
        
        return EvaluationMetrics(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1=f1,
            usefulness_score=0.0,  # Will be filled by LLM-as-judge
            helpfulness_score=0.0,  # Will be filled by LLM-as-judge
            correspondence_score=0.0,  # Will be filled by LLM-as-judge
            response_rate=response_rate,
            avg_response_length=avg_response_length,
            json_compliance_rate=json_compliance_rate
        )
    
    def _construct_judge_prompt(self, question: str, rationale: str) -> str:
        """Construct prompt for LLM-as-judge evaluation."""
        return f"""Please evaluate the following forecasting rationale on three dimensions:

Question: {question}

Rationale: {rationale}

Rate each dimension on a scale of 1-5 where:
- 1 = Very Poor
- 2 = Poor  
- 3 = Average
- 4 = Good
- 5 = Excellent

**Usefulness**: Does the rationale help make a better forecast? Does it provide actionable insights?

**Helpfulness**: Is the rationale clear, informative, and adds value to understanding the prediction?

**Correspondence**: Does the rationale directly relate to the question and address relevant factors?

Respond in JSON format:
{{
  "usefulness": <1-5>,
  "helpfulness": <1-5>, 
  "correspondence": <1-5>,
  "justification": "<brief explanation of ratings>"
}}"""
    
    async def run_llm_judge_evaluation(self, processed_df: pd.DataFrame,
                                     sample_size: int = 50) -> pd.DataFrame:
        """Run LLM-as-judge evaluation on rationales."""
        
        logger.info("Starting LLM-as-judge evaluation...")
        
        # Sample for evaluation
        if len(processed_df) > sample_size:
            sample_df = processed_df.sample(n=sample_size, random_state=42)
        else:
            sample_df = processed_df.copy()
        
        judge_results = []
        
        async with aiohttp.ClientSession() as session:
            for _, row in tqdm(sample_df.iterrows(), total=len(sample_df), desc="LLM Judge"):
                question = row.get('question', '')
                rationale = row.get('extracted_rationale', '')
                
                if not rationale or pd.isna(rationale):
                    # Skip rows without rationale
                    judge_results.append({
                        'usefulness': None,
                        'helpfulness': None,
                        'correspondence': None,
                        'justification': 'No rationale provided'
                    })
                    continue
                
                judge_prompt = self._construct_judge_prompt(question, rationale)
                response = await self.run_single_prediction(
                    session, self.judge_model_config, judge_prompt
                )
                
                if response['success']:
                    try:
                        # Parse JSON response
                        judge_data = json.loads(response['response'])
                        judge_results.append({
                            'usefulness': judge_data.get('usefulness'),
                            'helpfulness': judge_data.get('helpfulness'),
                            'correspondence': judge_data.get('correspondence'),
                            'justification': judge_data.get('justification', '')
                        })
                    except json.JSONDecodeError:
                        # Fallback parsing for non-JSON responses
                        response_text = response['response']
                        scores = self._extract_scores_from_text(response_text)
                        judge_results.append(scores)
                else:
                    judge_results.append({
                        'usefulness': None,
                        'helpfulness': None,
                        'correspondence': None,
                        'justification': f"Error: {response['error']}"
                    })
                
                await asyncio.sleep(0.5)  # Rate limiting
        
        # Add judge results to DataFrame
        judge_df = pd.DataFrame(judge_results)
        result_df = sample_df.copy()
        for col in ['usefulness', 'helpfulness', 'correspondence', 'justification']:
            result_df[f'judge_{col}'] = judge_df[col]
        
        return result_df
    
    def _extract_scores_from_text(self, text: str) -> Dict[str, Any]:
        """Extract scores from non-JSON judge responses."""
        scores = {'usefulness': None, 'helpfulness': None, 'correspondence': None, 'justification': ''}
        
        # Try to find numerical scores
        for dimension in ['usefulness', 'helpfulness', 'correspondence']:
            pattern = rf'{dimension}[:\s]*(\d+)'
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                score = int(match.group(1))
                if 1 <= score <= 5:
                    scores[dimension] = score
        
        scores['justification'] = text[:200]  # First 200 chars as justification
        return scores
    
    def calculate_feature_based_scores(self, processed_df: pd.DataFrame) -> pd.DataFrame:
        """Calculate automatic feature-based scores for rationales."""
        
        result_df = processed_df.copy()
        
        # Length-based usefulness (longer rationales might be more useful)
        rationale_lengths = result_df['extracted_rationale'].fillna('').str.len()
        result_df['auto_usefulness'] = np.clip(rationale_lengths / 500, 0, 5)  # Normalize to 0-5
        
        # Helpfulness based on specific keywords
        helpful_keywords = ['because', 'evidence', 'data', 'analysis', 'research', 
                           'study', 'trend', 'pattern', 'likelihood', 'probability']
        helpfulness_scores = []
        
        for rationale in result_df['extracted_rationale'].fillna(''):
            keyword_count = sum(1 for keyword in helpful_keywords 
                              if keyword in rationale.lower())
            score = min(keyword_count / 2, 5)  # Max score of 5
            helpfulness_scores.append(score)
        
        result_df['auto_helpfulness'] = helpfulness_scores
        
        # Correspondence based on question-rationale similarity
        correspondence_scores = []
        
        for _, row in result_df.iterrows():
            question = str(row.get('question', '')).lower()
            rationale = str(row.get('extracted_rationale', '')).lower()
            
            # Simple word overlap measure
            question_words = set(question.split())
            rationale_words = set(rationale.split())
            
            if len(question_words) > 0:
                overlap = len(question_words.intersection(rationale_words))
                score = min(overlap / len(question_words) * 10, 5)  # Scale to 0-5
            else:
                score = 0
            
            correspondence_scores.append(score)
        
        result_df['auto_correspondence'] = correspondence_scores
        
        return result_df
    
    def compute_correlations(self, evaluated_df: pd.DataFrame) -> Dict[str, float]:
        """Compute correlations between LLM judge scores and automatic metrics."""
        
        correlations = {}
        
        for dimension in ['usefulness', 'helpfulness', 'correspondence']:
            judge_col = f'judge_{dimension}'
            auto_col = f'auto_{dimension}'
            
            if judge_col in evaluated_df.columns and auto_col in evaluated_df.columns:
                # Filter out null values
                valid_data = evaluated_df[[judge_col, auto_col]].dropna()
                
                if len(valid_data) > 1:
                    pearson_corr, pearson_p = pearsonr(valid_data[judge_col], valid_data[auto_col])
                    spearman_corr, spearman_p = spearmanr(valid_data[judge_col], valid_data[auto_col])
                    
                    correlations[f'{dimension}_pearson'] = pearson_corr
                    correlations[f'{dimension}_pearson_p'] = pearson_p
                    correlations[f'{dimension}_spearman'] = spearman_corr
                    correlations[f'{dimension}_spearman_p'] = spearman_p
        
        return correlations
    
    def generate_evaluation_report(self, all_results: Dict[str, Any]) -> str:
        """Generate comprehensive evaluation report."""
        
        report_path = self.output_dir / "model_evaluation_report.json"
        
        report = {
            "evaluation_timestamp": datetime.now().isoformat(),
            "models_evaluated": list(all_results.keys()),
            "summary_metrics": {},
            "detailed_results": {},
            "correlations": self.correlation_results,
            "methodology": {
                "prompt_template": "json_components",
                "judge_model": self.judge_model_config.name,
                "metrics_calculated": ["accuracy", "precision", "recall", "f1", 
                                     "usefulness", "helpfulness", "correspondence"]
            }
        }
        
        # Aggregate metrics across models
        for model_key, result in all_results.items():
            metrics = result['metrics']
            report["detailed_results"][model_key] = {
                "accuracy": metrics.accuracy,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "response_rate": metrics.response_rate,
                "json_compliance_rate": metrics.json_compliance_rate,
                "avg_response_length": metrics.avg_response_length,
                "output_file": result['output_file']
            }
        
        # Save report
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Evaluation report saved to {report_path}")
        return str(report_path)
    
    def create_visualization(self, all_results: Dict[str, Any]) -> str:
        """Create evaluation visualizations."""
        
        # Prepare data for visualization
        viz_data = []
        for model_key, result in all_results.items():
            metrics = result['metrics']
            viz_data.append({
                'Model': result['model'],
                'Accuracy': metrics.accuracy,
                'Precision': metrics.precision,
                'Recall': metrics.recall,
                'F1': metrics.f1,
                'Response Rate': metrics.response_rate,
                'JSON Compliance': metrics.json_compliance_rate
            })
        
        viz_df = pd.DataFrame(viz_data)
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Model Evaluation Results', fontsize=16, fontweight='bold')
        
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1', 'Response Rate', 'JSON Compliance']
        
        for i, metric in enumerate(metrics_to_plot):
            row, col = i // 3, i % 3
            ax = axes[row, col]
            
            bars = ax.bar(viz_df['Model'], viz_df[metric], alpha=0.7)
            ax.set_title(f'{metric} by Model')
            ax.set_ylabel(metric)
            ax.tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        # Save visualization
        viz_path = self.output_dir / "model_evaluation_visualization.png"
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Visualization saved to {viz_path}")
        return str(viz_path)

async def run_comprehensive_evaluation():
    """Run comprehensive model evaluation."""
    
    logger.info("Starting comprehensive model evaluation...")
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Load dataset
    dataset_path = "datasets/standardized_dataset.csv"
    if not os.path.exists(dataset_path):
        logger.error(f"Dataset not found: {dataset_path}")
        return
    
    dataset_df = pd.read_csv(dataset_path)
    logger.info(f"Loaded dataset with {len(dataset_df)} records")
    
    # Models to evaluate
    models_to_evaluate = ["deepseek_r1", "llama_3_3", "llama_4", "gpt_4"]
    all_results = {}
    
    # Run evaluation for each model
    for model_key in models_to_evaluate:
        try:
            logger.info(f"Evaluating model: {model_key}")
            result = await evaluator.run_model_evaluation(
                model_key, dataset_df, sample_size=20  # Small sample for demo
            )
            all_results[model_key] = result
            
            # Run LLM-as-judge evaluation
            judge_df = await evaluator.run_llm_judge_evaluation(
                result['processed_df'], sample_size=10
            )
            
            # Calculate feature-based scores
            feature_df = evaluator.calculate_feature_based_scores(judge_df)
            
            # Compute correlations
            correlations = evaluator.compute_correlations(feature_df)
            evaluator.correlation_results[model_key] = correlations
            
            # Save enhanced results
            enhanced_path = evaluator.output_dir / f"{model_key}_enhanced_evaluation.csv"
            feature_df.to_csv(enhanced_path, index=False)
            
        except Exception as e:
            logger.error(f"Error evaluating {model_key}: {e}")
            continue
    
    # Generate reports and visualizations
    if all_results:
        report_path = evaluator.generate_evaluation_report(all_results)
        viz_path = evaluator.create_visualization(all_results)
        
        logger.info("Comprehensive evaluation completed!")
        logger.info(f"Report: {report_path}")
        logger.info(f"Visualization: {viz_path}")
    
    return all_results

def main():
    """Main execution function."""
    
    print("🚀 MODEL EVALUATION FRAMEWORK")
    print("=" * 50)
    print("Task 3.1: Running forecasts across multiple models")
    print("Task 3.2: Collecting accuracy, precision, recall, F1, and rationale scores")
    print("Task 3.3: Implementing LLM-as-judge scoring")
    print("Task 3.4: Computing correlations between human-like and automatic metrics")
    print("=" * 50)
    
    # Run the evaluation
    asyncio.run(run_comprehensive_evaluation())

if __name__ == "__main__":
    main()

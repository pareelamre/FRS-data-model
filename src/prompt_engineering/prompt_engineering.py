"""
Prompt Engineering Variants for Forecasting Analysis

Implements various prompt strategies including base prompts, rationale component prompts,
and automated JSON-formatted output enforcement for forecasting tasks.

Based on research in "Analyzing the Role of Context in Forecasting with Large Language Models"
and rationale framework components.

Author: Research Analysis Script
Date: September 2025
"""

import json
import pandas as pd
import numpy as np
import re
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PromptType(Enum):
    """Enumeration of different prompt types."""
    QUESTION_ONLY = "Q"
    QUESTION_BACKGROUND = "Q+B"
    QUESTION_BACKGROUND_NEWS = "Q+B+News"
    QUESTION_BACKGROUND_NEWS_RESOLUTION = "Q+B+News+R"
    FEW_SHOT = "Few-shot"
    RATIONALE_FRAMEWORK = "Rationale"
    COMPONENT_STRUCTURED = "Components"

@dataclass
class PromptTemplate:
    """Template for prompt construction."""
    name: str
    prompt_type: PromptType
    template: str
    requires_examples: bool = False
    requires_json_output: bool = False
    components: List[str] = None
    
    def __post_init__(self):
        if self.components is None:
            self.components = []

class PromptEngineer:
    """Main class for prompt engineering and variant generation."""
    
    def __init__(self, output_dir: str = "datasets"):
        self.output_dir = output_dir
        self.prompt_templates = self._initialize_templates()
        self.rationale_components = {
            "conditions": "What conditions or scenarios could affect this outcome?",
            "evidence": "What evidence supports or contradicts this prediction?", 
            "assumptions": "What key assumptions are you making?",
            "uncertainty": "What are the main sources of uncertainty?",
            "confidence": "How confident are you in this prediction?",
            "timeframe": "How might the timeframe affect this prediction?",
            "context": "What contextual factors are most relevant?",
            "alternatives": "What alternative outcomes should be considered?"
        }
        
    def _initialize_templates(self) -> Dict[str, PromptTemplate]:
        """Initialize all prompt templates."""
        templates = {}
        
        # Task 2.1: Base Prompts
        
        # Q - Question Only
        templates["question_only"] = PromptTemplate(
            name="Question Only",
            prompt_type=PromptType.QUESTION_ONLY,
            template="""Question: {question}

Please provide your prediction (yes/no) and brief reasoning."""
        )
        
        # Q+B - Question + Background
        templates["question_background"] = PromptTemplate(
            name="Question + Background",
            prompt_type=PromptType.QUESTION_BACKGROUND,
            template="""Question: {question}

Background Information:
{background}

Please provide your prediction (yes/no) and reasoning based on the background information."""
        )
        
        # Q+B+News - Question + Background + News
        templates["question_background_news"] = PromptTemplate(
            name="Question + Background + News",
            prompt_type=PromptType.QUESTION_BACKGROUND_NEWS,
            template="""Question: {question}

Background Information:
{background}

Recent News/Context:
{news}

Please provide your prediction (yes/no) and reasoning based on all available information."""
        )
        
        # Q+B+News+Resolution - Full Context
        templates["full_context"] = PromptTemplate(
            name="Full Context",
            prompt_type=PromptType.QUESTION_BACKGROUND_NEWS_RESOLUTION,
            template="""Question: {question}

Background Information:
{background}

Recent News/Context:
{news}

Resolution Criteria:
{resolution}

Please provide your prediction (yes/no) and comprehensive reasoning considering all provided context."""
        )
        
        # Few-shot Examples
        templates["few_shot"] = PromptTemplate(
            name="Few-shot Learning",
            prompt_type=PromptType.FEW_SHOT,
            template="""Here are some examples of similar forecasting questions and answers:

{examples}

Now, please answer the following question:

Question: {question}
Background: {background}
News: {news}

Please provide your prediction (yes/no) and reasoning following the pattern shown in the examples.""",
            requires_examples=True
        )
        
        # Task 2.2: Rationale Component Prompts
        
        templates["rationale_framework"] = PromptTemplate(
            name="Rationale Framework",
            prompt_type=PromptType.RATIONALE_FRAMEWORK,
            template="""Question: {question}

Background Information:
{background}

Recent News/Context:
{news}

When answering, please consider the following aspects:
- Conditions: What conditions or scenarios could affect this outcome?
- Evidence: What evidence supports or contradicts this prediction?
- Assumptions: What key assumptions are you making?
- Uncertainty: What are the main sources of uncertainty?

Please provide your prediction (yes/no) and comprehensive rationale addressing these components.""",
            components=["conditions", "evidence", "assumptions", "uncertainty"]
        )
        
        templates["comprehensive_rationale"] = PromptTemplate(
            name="Comprehensive Rationale",
            prompt_type=PromptType.RATIONALE_FRAMEWORK,
            template="""Question: {question}

Background Information:
{background}

Recent News/Context:
{news}

Please provide a thorough analysis considering:
1. Conditions: What specific conditions could influence the outcome?
2. Evidence: What supporting or contradicting evidence exists?
3. Assumptions: What assumptions underlie your reasoning?
4. Uncertainty: What are the key uncertainties and unknowns?
5. Confidence: How confident are you in your prediction?
6. Timeframe: How does timing affect your prediction?
7. Context: What broader contextual factors matter?
8. Alternatives: What alternative scenarios should be considered?

Provide your prediction (yes/no) and detailed rationale addressing each component.""",
            components=["conditions", "evidence", "assumptions", "uncertainty", "confidence", "timeframe", "context", "alternatives"]
        )
        
        # Task 2.3: JSON-formatted Output Enforcement
        
        templates["json_basic"] = PromptTemplate(
            name="JSON Basic Output",
            prompt_type=PromptType.COMPONENT_STRUCTURED,
            template="""Question: {question}

Background Information:
{background}

Recent News/Context:
{news}

Please respond in the following JSON format:

{{
  "answer": "yes/no",
  "rationale": "Your detailed reasoning here"
}}

Make sure your response is valid JSON.""",
            requires_json_output=True
        )
        
        templates["json_components"] = PromptTemplate(
            name="JSON Components Output",
            prompt_type=PromptType.COMPONENT_STRUCTURED,
            template="""Question: {question}

Background Information:
{background}

Recent News/Context:
{news}

Please respond in the following JSON format:

{{
  "answer": "yes/no",
  "rationale": "Your overall reasoning",
  "components": {{
    "conditions": "Key conditions affecting the outcome",
    "evidence": "Supporting or contradicting evidence",
    "assumptions": "Key assumptions made",
    "uncertainty": "Main sources of uncertainty",
    "confidence": "Your confidence level and reasoning"
  }}
}}

Ensure your response is valid JSON and addresses all components.""",
            requires_json_output=True,
            components=["conditions", "evidence", "assumptions", "uncertainty", "confidence"]
        )
        
        templates["json_comprehensive"] = PromptTemplate(
            name="JSON Comprehensive Output",
            prompt_type=PromptType.COMPONENT_STRUCTURED,
            template="""Question: {question}

Background Information:
{background}

Recent News/Context:
{news}

Resolution Criteria:
{resolution}

Please provide a comprehensive analysis in the following JSON format:

{{
  "answer": "yes/no",
  "rationale": "Your comprehensive reasoning",
  "confidence_score": "0.0-1.0",
  "components": {{
    "conditions": "Specific conditions that could influence the outcome",
    "evidence": "Evidence supporting or contradicting your prediction", 
    "assumptions": "Key assumptions underlying your reasoning",
    "uncertainty": "Primary sources of uncertainty and risk factors",
    "confidence": "Explanation of your confidence level",
    "timeframe": "How timing affects your prediction",
    "context": "Relevant contextual factors",
    "alternatives": "Alternative scenarios or outcomes to consider"
  }},
  "metadata": {{
    "reasoning_depth": "superficial/moderate/deep",
    "information_completeness": "low/medium/high",
    "prediction_difficulty": "easy/moderate/hard"
  }}
}}

Ensure your response is valid JSON.""",
            requires_json_output=True,
            components=["conditions", "evidence", "assumptions", "uncertainty", "confidence", "timeframe", "context", "alternatives"]
        )
        
        return templates
    
    def generate_prompt(self, template_name: str, question: str, 
                       background: str = "", news: str = "", 
                       resolution: str = "", examples: List[Dict] = None) -> str:
        """Generate a prompt using the specified template."""
        
        if template_name not in self.prompt_templates:
            raise ValueError(f"Template '{template_name}' not found. Available: {list(self.prompt_templates.keys())}")
        
        template = self.prompt_templates[template_name]
        
        # Prepare variables for formatting
        format_vars = {
            "question": str(question).strip() if pd.notna(question) else "",
            "background": str(background).strip() if pd.notna(background) and str(background) != 'nan' else "Not provided",
            "news": str(news).strip() if pd.notna(news) and str(news) != 'nan' else "Not provided", 
            "resolution": str(resolution).strip() if pd.notna(resolution) and str(resolution) != 'nan' else "Not provided"
        }
        
        # Handle few-shot examples
        if template.requires_examples and examples:
            formatted_examples = self._format_examples(examples)
            format_vars["examples"] = formatted_examples
        elif template.requires_examples:
            format_vars["examples"] = "No examples provided"
        
        # Generate the prompt
        prompt = template.template.format(**format_vars)
        
        return prompt
    
    def _format_examples(self, examples: List[Dict]) -> str:
        """Format examples for few-shot prompts."""
        formatted = []
        
        for i, example in enumerate(examples, 1):
            example_text = f"Example {i}:\n"
            example_text += f"Question: {example.get('question', '')}\n"
            if example.get('background'):
                example_text += f"Background: {example['background']}\n"
            if example.get('news'):
                example_text += f"News: {example['news']}\n"
            example_text += f"Answer: {example.get('answer', '')}\n"
            example_text += f"Reasoning: {example.get('rationale', '')}\n"
            formatted.append(example_text)
        
        return "\n\n".join(formatted)
    
    def validate_json_response(self, response: str) -> Tuple[bool, Optional[Dict], str]:
        """Validate and parse JSON response."""
        try:
            # Clean the response (remove potential markdown formatting)
            cleaned_response = self._clean_json_response(response)
            
            # Parse JSON
            parsed = json.loads(cleaned_response)
            
            # Basic validation
            if "answer" not in parsed:
                return False, None, "Missing 'answer' field"
            
            if parsed["answer"].lower() not in ["yes", "no"]:
                return False, None, f"Invalid answer: {parsed['answer']}. Must be 'yes' or 'no'"
            
            if "rationale" not in parsed:
                return False, None, "Missing 'rationale' field"
            
            return True, parsed, "Valid JSON response"
            
        except json.JSONDecodeError as e:
            return False, None, f"JSON parsing error: {str(e)}"
        except Exception as e:
            return False, None, f"Validation error: {str(e)}"
    
    def _clean_json_response(self, response: str) -> str:
        """Clean JSON response by removing markdown formatting and extra text."""
        # Remove markdown code blocks
        response = re.sub(r'```json\s*', '', response)
        response = re.sub(r'```\s*', '', response)
        
        # Find JSON object boundaries
        start_idx = response.find('{')
        if start_idx == -1:
            raise ValueError("No JSON object found in response")
        
        # Find the matching closing brace
        brace_count = 0
        end_idx = start_idx
        
        for i in range(start_idx, len(response)):
            if response[i] == '{':
                brace_count += 1
            elif response[i] == '}':
                brace_count -= 1
                if brace_count == 0:
                    end_idx = i
                    break
        
        return response[start_idx:end_idx + 1]
    
    def generate_prompt_variants(self, df: pd.DataFrame, 
                                template_names: List[str] = None) -> pd.DataFrame:
        """Generate prompt variants for a dataset."""
        
        if template_names is None:
            template_names = list(self.prompt_templates.keys())
        
        logger.info(f"Generating prompt variants for {len(df)} records using {len(template_names)} templates")
        
        # Create expanded dataframe
        variant_records = []
        
        for idx, row in df.iterrows():
            for template_name in template_names:
                try:
                    prompt = self.generate_prompt(
                        template_name=template_name,
                        question=str(row.get('question', '')),
                        background=str(row.get('background', '')),
                        news=str(row.get('news', '')),
                        resolution=str(row.get('resolution', ''))
                    )
                    
                    variant_record = {
                        'original_id': row.get('original_id', idx),
                        'question': row.get('question', ''),
                        'background': row.get('background', ''),
                        'news': row.get('news', ''),
                        'resolution': row.get('resolution', ''),
                        'ground_truth': row.get('resolution', row.get('answer', '')),
                        'template_name': template_name,
                        'template_type': self.prompt_templates[template_name].prompt_type.value,
                        'requires_json': self.prompt_templates[template_name].requires_json_output,
                        'prompt': prompt,
                        'components': ','.join(self.prompt_templates[template_name].components)
                    }
                    
                    # Copy additional columns
                    for col in row.index:
                        if col not in variant_record:
                            variant_record[col] = row[col]
                    
                    variant_records.append(variant_record)
                    
                except Exception as e:
                    logger.warning(f"Error generating prompt for record {idx}, template {template_name}: {e}")
                    continue
        
        variant_df = pd.DataFrame(variant_records)
        logger.info(f"Generated {len(variant_df)} prompt variants")
        
        return variant_df
    
    def create_evaluation_framework(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Create framework for evaluating prompt variants."""
        
        framework = {
            "prompt_types": {
                "base_prompts": ["question_only", "question_background", "question_background_news", "full_context"],
                "few_shot": ["few_shot"],
                "rationale_framework": ["rationale_framework", "comprehensive_rationale"],
                "json_structured": ["json_basic", "json_components", "json_comprehensive"]
            },
            "evaluation_metrics": {
                "accuracy": "Correct predictions vs ground truth",
                "rationale_quality": "Quality of reasoning provided",
                "component_completeness": "Coverage of rationale components",
                "json_validity": "Validity of JSON output format",
                "response_length": "Length of generated responses",
                "confidence_calibration": "Alignment of confidence with accuracy"
            },
            "comparison_dimensions": {
                "context_amount": "Effect of adding more context (Q vs Q+B vs Q+B+News)",
                "structure_impact": "Free-form vs structured JSON output",
                "rationale_depth": "Basic vs comprehensive rationale frameworks",
                "few_shot_benefit": "Performance gain from examples"
            }
        }
        
        return framework
    
    def save_prompt_variants(self, variants_df: pd.DataFrame, 
                           filename: str = "prompt_variants.csv") -> str:
        """Save prompt variants to file."""
        
        import os
        output_path = os.path.join(self.output_dir, filename)
        variants_df.to_csv(output_path, index=False)
        
        # Save template documentation
        doc_path = os.path.join(self.output_dir, "prompt_templates_documentation.txt")
        with open(doc_path, 'w', encoding='utf-8') as f:
            f.write("PROMPT ENGINEERING TEMPLATES DOCUMENTATION\n")
            f.write("=" * 50 + "\n\n")
            
            for name, template in self.prompt_templates.items():
                f.write(f"Template: {name}\n")
                f.write(f"Type: {template.prompt_type.value}\n")
                f.write(f"Requires Examples: {template.requires_examples}\n")
                f.write(f"JSON Output: {template.requires_json_output}\n")
                f.write(f"Components: {', '.join(template.components) if template.components else 'None'}\n")
                f.write(f"Template:\n{template.template}\n")
                f.write("-" * 40 + "\n\n")
        
        logger.info(f"Prompt variants saved to: {output_path}")
        logger.info(f"Documentation saved to: {doc_path}")
        
        return output_path

def main():
    """Demo function for prompt engineering."""
    print("🔧 Prompt Engineering Variants for Forecasting")
    print("=" * 60)
    
    # Initialize prompt engineer
    engineer = PromptEngineer(output_dir="datasets")
    
    # Load existing dataset
    import os
    if os.path.exists('datasets/filtered_dataset.csv'):
        print("📊 Loading filtered dataset...")
        df = pd.read_csv('datasets/filtered_dataset.csv')
        print(f"   Loaded {len(df)} records")
        
        # Generate sample prompts for first few records
        print("\n🔧 Generating sample prompts...")
        sample_df = df.head(3)  # Use first 3 records for demonstration
        
        # Test each prompt type
        prompt_types = [
            "question_only",
            "question_background", 
            "question_background_news",
            "full_context",
            "rationale_framework",
            "json_basic",
            "json_components"
        ]
        
        print(f"\n📝 Testing {len(prompt_types)} prompt templates:")
        for template_name in prompt_types:
            print(f"   ✓ {template_name}")
        
        # Generate all variants for sample data
        variants_df = engineer.generate_prompt_variants(sample_df, prompt_types)
        
        # Save to file
        output_path = engineer.save_prompt_variants(variants_df, "sample_prompt_variants.csv")
        
        print(f"\n✅ Generated {len(variants_df)} prompt variants")
        print(f"   📁 Saved to: {output_path}")
        
        # Show sample prompts
        print(f"\n📋 SAMPLE PROMPT EXAMPLES:")
        for template_name in ["question_only", "json_components"]:
            print(f"\n--- {template_name.upper()} ---")
            sample_prompt = engineer.generate_prompt(
                template_name=template_name,
                question=df.iloc[0]['question'],
                background=df.iloc[0]['background'],
                news=df.iloc[0]['news']
            )
            print(sample_prompt[:300] + "..." if len(sample_prompt) > 300 else sample_prompt)
        
        # Generate evaluation framework
        framework = engineer.create_evaluation_framework(df)
        
        framework_path = os.path.join("datasets", "evaluation_framework.json")
        with open(framework_path, 'w', encoding='utf-8') as f:
            json.dump(framework, f, indent=2)
        
        print(f"\n📈 Evaluation framework saved to: {framework_path}")
        
        # Summary
        print(f"\n🎯 PROMPT ENGINEERING SUMMARY:")
        print(f"   📊 Base prompts: 4 variants (Q, Q+B, Q+B+News, Q+B+News+R)")
        print(f"   🧠 Rationale prompts: 2 variants (framework, comprehensive)")
        print(f"   📝 JSON prompts: 3 variants (basic, components, comprehensive)")
        print(f"   🎯 Few-shot: 1 variant (with examples)")
        print(f"   📁 All outputs in: datasets/")
        
    else:
        print("❌ No filtered dataset found. Run dataset preparation first.")
        print("   Expected: datasets/filtered_dataset.csv")

if __name__ == "__main__":
    main()

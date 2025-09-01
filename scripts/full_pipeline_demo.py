#!/usr/bin/env python3
"""
Full Pipeline Demo - Complete Forecasting Analysis System
Demonstrates the integration of dataset preparation, prompt engineering, and response validation.
"""

import os
import pandas as pd
import json
import logging
from typing import Dict, List, Any

# Import our modules
from dataset_preparation import DatasetParser, DatasetFilter, DatasetUnifier
from prompt_engineering import PromptEngineer
from response_validation import ResponseValidator, PromptExecutor

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ForecastingPipelineDemo:
    """Demonstrates complete forecasting analysis pipeline."""
    
    def __init__(self, datasets_dir: str = "datasets"):
        self.datasets_dir = datasets_dir
        self.output_dir = datasets_dir
        
        # Initialize components
        self.dataset_parser = DatasetParser()
        self.dataset_filter = DatasetFilter()
        self.dataset_unifier = DatasetUnifier()
        self.prompt_engineer = PromptEngineer()
        self.response_validator = ResponseValidator()
        self.prompt_executor = PromptExecutor(output_dir=self.output_dir)
        
        # Ensure output directory exists
        os.makedirs(self.datasets_dir, exist_ok=True)
    
    def demo_dataset_preparation(self) -> str:
        """Demonstrate dataset preparation capabilities."""
        print("\n📁 DATASET PREPARATION DEMO")
        print("=" * 50)
        
        # Check for existing standardized dataset
        standardized_path = os.path.join(self.datasets_dir, "standardized_dataset.csv")
        
        if os.path.exists(standardized_path):
            print(f"✅ Loading existing standardized dataset: {standardized_path}")
            df = pd.read_csv(standardized_path)
        else:
            print("⚠️  No standardized dataset found. Using sample data for demo.")
            # Create sample data for demonstration
            sample_data = [
                {
                    'question': 'Will the global average temperature in 2025 be higher than in 2024?',
                    'background': 'Climate change continues to affect global temperatures.',
                    'news': 'Recent studies show continued warming trends.',
                    'resolution': 'TBD',
                    'answer': 'yes',
                    'rationale': 'Based on current warming trends and climate models.'
                },
                {
                    'question': 'Will SpaceX successfully land astronauts on Mars by 2030?',
                    'background': 'SpaceX has been developing Mars colonization technology.',
                    'news': 'Recent Starship tests show promising results.',
                    'resolution': 'TBD',
                    'answer': 'no',
                    'rationale': 'Technical challenges and timeline constraints make this unlikely.'
                }
            ]
            df = pd.DataFrame(sample_data)
            df.to_csv(standardized_path, index=False)
            print(f"📄 Created sample dataset: {standardized_path}")
        
        print(f"📊 Dataset shape: {df.shape}")
        print(f"📋 Columns: {list(df.columns)}")
        
        # Show sample records
        print("\n🔍 Sample records:")
        for idx, row in df.head(2).iterrows():
            print(f"\nRecord {idx + 1}:")
            print(f"  Question: {row['question'][:80]}...")
            print(f"  Answer: {row.get('answer', 'N/A')}")
        
        return standardized_path
    
    def demo_prompt_engineering(self, dataset_path: str) -> List[Dict[str, Any]]:
        """Demonstrate prompt engineering capabilities."""
        print("\n🎯 PROMPT ENGINEERING DEMO")
        print("=" * 50)
        
        # Load dataset
        df = pd.read_csv(dataset_path)
        sample_record = df.iloc[0].to_dict()
        
        print(f"📝 Generating prompts for: {sample_record['question'][:60]}...")
        
        # Generate different prompt variants using the actual PromptEngineer methods
        prompt_variants = []
        
        # Available template types based on the actual implementation
        template_types = [
            'question_only', 'question_background', 'question_background_news',
            'full_context', 'few_shot', 'rationale_framework', 
            'comprehensive_rationale', 'json_basic', 'json_components', 
            'json_comprehensive'
        ]
        
        for template_name in template_types:
            try:
                prompt = self.prompt_engineer.generate_prompt(
                    template_name=template_name,
                    question=sample_record['question'],
                    background=sample_record.get('background', ''),
                    news=sample_record.get('news', ''),
                    resolution=sample_record.get('resolution', '')
                )
                
                prompt_variants.append({
                    'template_name': template_name,
                    'prompt': prompt,
                    'category': self._get_template_category(template_name)
                })
                print(f"✅ Generated {template_name} prompt")
            except Exception as e:
                print(f"❌ Error generating {template_name}: {e}")
        
        print(f"\n📈 Total prompts generated: {len(prompt_variants)}")
        
        # Save prompt variants
        if prompt_variants:
            prompts_df = pd.DataFrame(prompt_variants)
            prompts_path = os.path.join(self.output_dir, "demo_prompt_variants.csv")
            prompts_df.to_csv(prompts_path, index=False)
            print(f"💾 Saved prompt variants to: {prompts_path}")
        
        return prompt_variants
    
    def _get_template_category(self, template_name: str) -> str:
        """Get category for template name."""
        if 'json' in template_name:
            return 'json'
        elif any(x in template_name for x in ['reasoning', 'evidence', 'uncertainty']):
            return 'rationale'
        elif 'few_shot' in template_name:
            return 'few_shot'
        else:
            return 'base'
    
    def demo_response_validation(self, prompt_variants: List[Dict[str, Any]]) -> str:
        """Demonstrate response validation capabilities."""
        print("\n✅ RESPONSE VALIDATION DEMO")
        print("=" * 50)
        
        # Create sample responses for different prompt types
        sample_responses = [
            {
                'template_name': 'question_only',
                'response': 'Yes, I believe this will happen based on current trends and available evidence.'
            },
            {
                'template_name': 'json_basic',
                'response': '''```json
{
  "answer": "no",
  "rationale": "The technical challenges and timeline constraints make this scenario unlikely within the given timeframe."
}
```'''
            },
            {
                'template_name': 'json_components',
                'response': '''```json
{
  "answer": "yes",
  "rationale": "Climate models and current trends support this prediction.",
  "components": {
    "conditions": "Current climate patterns continue",
    "evidence": "Temperature records and climate model outputs",
    "assumptions": "No major volcanic eruptions or solar events",
    "uncertainty": "Natural climate variability could affect results",
    "confidence": "High confidence based on scientific consensus"
  }
}
```'''
            }
        ]
        
        # Create responses DataFrame
        responses_df = pd.DataFrame(sample_responses)
        
        # Add prompt information
        for idx, response in enumerate(sample_responses):
            template_name = response['template_name']
            matching_prompts = [p for p in prompt_variants if p['template_name'] == template_name]
            if matching_prompts:
                responses_df.loc[idx, 'prompt'] = matching_prompts[0]['prompt']
        
        print(f"🔍 Processing {len(responses_df)} sample responses...")
        
        # Process responses
        processed_df = self.prompt_executor.process_responses(responses_df)
        
        # Save processed responses
        output_path = self.prompt_executor.save_processed_responses(
            processed_df, "demo_full_pipeline_responses.csv"
        )
        
        print(f"📊 Validation Results:")
        print(f"   Total responses: {len(processed_df)}")
        print(f"   Valid responses: {processed_df['is_valid'].sum()}")
        print(f"   Validation rate: {processed_df['is_valid'].mean():.1%}")
        print(f"   Answer extraction rate: {(processed_df['extracted_answer'].notna()).mean():.1%}")
        
        return output_path
    
    def run_full_demo(self):
        """Run complete pipeline demonstration."""
        print("🚀 FORECASTING ANALYSIS PIPELINE DEMO")
        print("=" * 60)
        print("Demonstrating integration of:")
        print("  1. Dataset Preparation")
        print("  2. Prompt Engineering")
        print("  3. Response Validation")
        print("=" * 60)
        
        try:
            # Step 1: Dataset Preparation
            dataset_path = self.demo_dataset_preparation()
            
            # Step 2: Prompt Engineering
            prompt_variants = self.demo_prompt_engineering(dataset_path)
            
            # Step 3: Response Validation
            validation_output = self.demo_response_validation(prompt_variants)
            
            # Summary
            print("\n🎉 PIPELINE DEMO COMPLETE")
            print("=" * 50)
            print("✅ All components working together successfully!")
            print(f"📁 All outputs saved to: {self.datasets_dir}/")
            print("\n📋 Generated Files:")
            
            # List generated files
            for filename in os.listdir(self.datasets_dir):
                if filename.startswith('demo_'):
                    filepath = os.path.join(self.datasets_dir, filename)
                    size = os.path.getsize(filepath)
                    print(f"   • {filename} ({size:,} bytes)")
            
            print("\n🔄 Ready for forecasting analysis with:")
            print("   • Multiple prompt templates")
            print("   • Automated response validation")
            print("   • Comprehensive error handling")
            print("   • Structured output formats")
            
        except Exception as e:
            logger.error(f"Pipeline demo failed: {e}")
            print(f"\n❌ Demo failed: {e}")
            raise

def main():
    """Run the full pipeline demonstration."""
    demo = ForecastingPipelineDemo()
    demo.run_full_demo()

if __name__ == "__main__":
    main()

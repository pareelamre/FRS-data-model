"""
Prompt Execution and Response Validation Utilities

Utilities for executing prompts with LLMs and validating JSON responses
for forecasting tasks.

Author: Research Analysis Script
Date: September 2025
"""

import json
import pandas as pd
import re
from typing import Dict, List, Optional, Any, Tuple
import logging
from dataclasses import dataclass
from .prompt_engineering import PromptEngineer

logger = logging.getLogger(__name__)

@dataclass
class ResponseValidation:
    """Container for response validation results."""
    is_valid: bool
    parsed_response: Optional[Dict]
    validation_errors: List[str]
    cleaned_response: str
    answer_extracted: Optional[str]
    rationale_extracted: Optional[str]

class ResponseValidator:
    """Validates and parses LLM responses."""
    
    def __init__(self):
        self.answer_patterns = [
            r'\b(yes|no)\b',
            r'"answer"\s*:\s*"(yes|no)"',
            r'answer:\s*(yes|no)',
            r'prediction:\s*(yes|no)',
            r'my prediction is\s*(yes|no)'
        ]
    
    def validate_response(self, response: str, expected_format: str = "text") -> ResponseValidation:
        """
        Validate and parse a response based on expected format.
        
        Args:
            response: Raw response from LLM
            expected_format: "text", "json", or "structured"
        """
        
        if expected_format == "json":
            return self._validate_json_response(response)
        elif expected_format == "structured":
            return self._validate_structured_response(response)
        else:
            return self._validate_text_response(response)
    
    def _validate_json_response(self, response: str) -> ResponseValidation:
        """Validate JSON-formatted response."""
        errors = []
        
        try:
            # Clean the response
            cleaned = self._clean_json_response(response)
            
            # Parse JSON
            parsed = json.loads(cleaned)
            
            # Extract core fields
            answer = parsed.get("answer", "").lower().strip()
            rationale = parsed.get("rationale", "")
            
            # Validate answer
            if answer not in ["yes", "no"]:
                errors.append(f"Invalid answer: '{answer}'. Must be 'yes' or 'no'")
            
            # Validate rationale
            if not rationale or len(rationale.strip()) < 10:
                errors.append("Rationale too short or missing")
            
            # Validate components if present
            if "components" in parsed:
                component_errors = self._validate_components(parsed["components"])
                errors.extend(component_errors)
            
            # Validate confidence score if present
            if "confidence_score" in parsed:
                try:
                    conf_score = float(parsed["confidence_score"])
                    if not 0 <= conf_score <= 1:
                        errors.append(f"Confidence score {conf_score} not in range [0,1]")
                except (ValueError, TypeError):
                    errors.append("Invalid confidence score format")
            
            return ResponseValidation(
                is_valid=len(errors) == 0,
                parsed_response=parsed,
                validation_errors=errors,
                cleaned_response=cleaned,
                answer_extracted=answer if answer in ["yes", "no"] else None,
                rationale_extracted=rationale
            )
            
        except json.JSONDecodeError as e:
            return ResponseValidation(
                is_valid=False,
                parsed_response=None,
                validation_errors=[f"JSON parsing error: {str(e)}"],
                cleaned_response=response,
                answer_extracted=self._extract_answer_fallback(response),
                rationale_extracted=self._extract_rationale_fallback(response)
            )
        except Exception as e:
            return ResponseValidation(
                is_valid=False,
                parsed_response=None,
                validation_errors=[f"Validation error: {str(e)}"],
                cleaned_response=response,
                answer_extracted=self._extract_answer_fallback(response),
                rationale_extracted=self._extract_rationale_fallback(response)
            )
    
    def _validate_text_response(self, response: str) -> ResponseValidation:
        """Validate free-text response."""
        errors = []
        
        # Extract answer
        answer = self._extract_answer_fallback(response)
        if not answer:
            errors.append("Could not extract yes/no answer")
        
        # Extract rationale
        rationale = self._extract_rationale_fallback(response)
        if not rationale or len(rationale.strip()) < 20:
            errors.append("Rationale too short or unclear")
        
        return ResponseValidation(
            is_valid=len(errors) == 0,
            parsed_response={"answer": answer, "rationale": rationale},
            validation_errors=errors,
            cleaned_response=response.strip(),
            answer_extracted=answer,
            rationale_extracted=rationale
        )
    
    def _validate_structured_response(self, response: str) -> ResponseValidation:
        """Validate structured but non-JSON response."""
        # Try JSON first, fall back to text parsing
        json_result = self._validate_json_response(response)
        if json_result.is_valid:
            return json_result
        
        return self._validate_text_response(response)
    
    def _validate_components(self, components: Dict) -> List[str]:
        """Validate component fields in JSON response."""
        errors = []
        required_components = ["conditions", "evidence", "assumptions", "uncertainty", "confidence"]
        
        for component in required_components:
            if component not in components:
                errors.append(f"Missing component: {component}")
            elif not components[component] or len(str(components[component]).strip()) < 5:
                errors.append(f"Component '{component}' too short or empty")
        
        return errors
    
    def _clean_json_response(self, response: str) -> str:
        """Clean JSON response by removing markdown and extra text."""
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
    
    def _extract_answer_fallback(self, response: str) -> Optional[str]:
        """Extract yes/no answer using regex patterns."""
        response_lower = response.lower()
        
        for pattern in self.answer_patterns:
            match = re.search(pattern, response_lower, re.IGNORECASE)
            if match:
                if len(match.groups()) > 0:
                    return match.group(1).lower()
                else:
                    # Find yes/no in the match
                    match_text = match.group(0).lower()
                    if 'yes' in match_text:
                        return 'yes'
                    elif 'no' in match_text:
                        return 'no'
        
        return None
    
    def _extract_rationale_fallback(self, response: str) -> str:
        """Extract rationale from free-text response."""
        # Remove common prefixes
        response = re.sub(r'^(answer|prediction|my answer is|i predict):\s*', '', response, flags=re.IGNORECASE)
        response = re.sub(r'^(yes|no)\.?\s*', '', response, flags=re.IGNORECASE)
        
        # Look for reasoning indicators
        reasoning_patterns = [
            r'(?:because|since|as|reasoning|rationale)[:.]?\s*(.+)',
            r'(?:explanation|justification)[:.]?\s*(.+)',
            r'(?:my reasoning is|the reason is)[:.]?\s*(.+)'
        ]
        
        for pattern in reasoning_patterns:
            match = re.search(pattern, response, re.IGNORECASE | re.DOTALL)
            if match:
                return match.group(1).strip()
        
        # If no specific pattern, return the whole response cleaned
        return response.strip()

class PromptExecutor:
    """Executes prompts and processes responses."""
    
    def __init__(self, output_dir: str = "datasets"):
        self.output_dir = output_dir
        self.validator = ResponseValidator()
        self.engineer = PromptEngineer(output_dir)
    
    def process_responses(self, responses_df: pd.DataFrame) -> pd.DataFrame:
        """
        Process a DataFrame containing prompts and responses.
        
        Expected columns: prompt, response, template_name, requires_json
        """
        
        processed_responses = []
        
        for idx, row in responses_df.iterrows():
            try:
                response = str(row.get('response', ''))
                requires_json = row.get('requires_json', False)
                
                # Determine expected format
                if requires_json:
                    expected_format = "json"
                elif 'json' in str(row.get('template_name', '')).lower():
                    expected_format = "json"
                else:
                    expected_format = "text"
                
                # Validate response
                validation = self.validator.validate_response(response, expected_format)
                
                # Create processed record
                processed_record = {
                    'original_index': idx,
                    'template_name': row.get('template_name', ''),
                    'prompt': row.get('prompt', ''),
                    'response': response,
                    'is_valid': validation.is_valid,
                    'validation_errors': '; '.join(validation.validation_errors),
                    'extracted_answer': validation.answer_extracted,
                    'extracted_rationale': validation.rationale_extracted,
                    'cleaned_response': validation.cleaned_response,
                    'expected_format': expected_format
                }
                
                # Add parsed JSON components if available
                if validation.parsed_response:
                    if 'components' in validation.parsed_response:
                        components = validation.parsed_response['components']
                        for comp_name, comp_value in components.items():
                            processed_record[f'component_{comp_name}'] = comp_value
                    
                    if 'confidence_score' in validation.parsed_response:
                        processed_record['confidence_score'] = validation.parsed_response['confidence_score']
                    
                    if 'metadata' in validation.parsed_response:
                        metadata = validation.parsed_response['metadata']
                        for meta_name, meta_value in metadata.items():
                            processed_record[f'metadata_{meta_name}'] = meta_value
                
                # Copy other columns from original
                for col in row.index:
                    if col not in processed_record:
                        processed_record[col] = row[col]
                
                processed_responses.append(processed_record)
                
            except Exception as e:
                logger.warning(f"Error processing response at index {idx}: {e}")
                # Create error record
                error_record = {
                    'original_index': idx,
                    'template_name': row.get('template_name', ''),
                    'is_valid': False,
                    'validation_errors': f"Processing error: {str(e)}",
                    'extracted_answer': None,
                    'extracted_rationale': None
                }
                processed_responses.append(error_record)
        
        return pd.DataFrame(processed_responses)
    
    def generate_validation_report(self, processed_df: pd.DataFrame) -> Dict[str, Any]:
        """Generate validation report for processed responses."""
        
        report = {
            'total_responses': int(len(processed_df)),
            'valid_responses': int(processed_df['is_valid'].sum()),
            'invalid_responses': int((~processed_df['is_valid']).sum()),
            'validation_rate': float(processed_df['is_valid'].mean()),
            'template_performance': {},
            'common_errors': {},
            'answer_extraction_rate': float((processed_df['extracted_answer'].notna()).mean()),
            'rationale_extraction_rate': float((processed_df['extracted_rationale'].notna()).mean())
        }
        
        # Template-specific performance
        for template in processed_df['template_name'].unique():
            template_df = processed_df[processed_df['template_name'] == template]
            report['template_performance'][template] = {
                'total': int(len(template_df)),
                'valid': int(template_df['is_valid'].sum()),
                'validation_rate': float(template_df['is_valid'].mean()),
                'answer_extraction_rate': float((template_df['extracted_answer'].notna()).mean())
            }
        
        # Common errors
        all_errors = processed_df['validation_errors'].dropna()
        error_counts = {}
        for errors_str in all_errors:
            if errors_str:
                for error in errors_str.split(';'):
                    error = error.strip()
                    if error:
                        error_counts[error] = error_counts.get(error, 0) + 1
        
        # Top 10 most common errors
        report['common_errors'] = dict(sorted(error_counts.items(), key=lambda x: x[1], reverse=True)[:10])
        
        return report
    
    def save_processed_responses(self, processed_df: pd.DataFrame, 
                               filename: str = "processed_responses.csv") -> str:
        """Save processed responses and validation report."""
        
        import os
        
        # Save processed responses
        output_path = os.path.join(self.output_dir, filename)
        processed_df.to_csv(output_path, index=False)
        
        # Generate and save validation report
        report = self.generate_validation_report(processed_df)
        report_path = os.path.join(self.output_dir, "response_validation_report.json")
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Processed responses saved to: {output_path}")
        logger.info(f"Validation report saved to: {report_path}")
        
        return output_path

def main():
    """Demo function for response validation."""
    print("🔍 Response Validation Demo")
    print("=" * 40)
    
    # Create some sample responses to validate
    sample_responses = [
        {
            'template_name': 'json_components',
            'requires_json': True,
            'response': '''```json
{
  "answer": "yes",
  "rationale": "Based on historical data, cherry blossoms in Tokyo typically reach full bloom between March 28-31. Given that 2024 weather patterns are similar to recent years, there is a high probability they will bloom before April 5.",
  "components": {
    "conditions": "Weather patterns similar to historical average",
    "evidence": "Historical bloom dates from 2013-2023 show average of March 28-31",
    "assumptions": "Weather remains consistent with recent patterns",
    "uncertainty": "Unusual weather events could delay or accelerate blooming",
    "confidence": "High confidence based on consistent historical pattern"
  }
}
```'''
        },
        {
            'template_name': 'question_only',
            'requires_json': False,
            'response': "Yes, I predict the cherry blossoms will reach full bloom before April 5, 2024. My reasoning is that historical data shows Tokyo cherry blossoms typically bloom in late March to early April, and weather conditions appear normal for this year."
        },
        {
            'template_name': 'json_basic',
            'requires_json': True,
            'response': "I think the answer is yes because of the timing and historical patterns."  # Invalid JSON
        }
    ]
    
    # Create DataFrame
    sample_df = pd.DataFrame(sample_responses)
    
    # Process responses
    executor = PromptExecutor(output_dir="datasets")
    processed_df = executor.process_responses(sample_df)
    
    # Save results
    output_path = executor.save_processed_responses(processed_df, "demo_processed_responses.csv")
    
    print(f"✅ Processed {len(processed_df)} sample responses")
    print(f"📁 Saved to: {output_path}")
    
    # Show validation summary
    report = executor.generate_validation_report(processed_df)
    print(f"\n📊 VALIDATION SUMMARY:")
    print(f"   Valid responses: {report['valid_responses']}/{report['total_responses']} ({report['validation_rate']*100:.1f}%)")
    print(f"   Answer extraction rate: {report['answer_extraction_rate']*100:.1f}%")
    print(f"   Rationale extraction rate: {report['rationale_extraction_rate']*100:.1f}%")
    
    if report['common_errors']:
        print(f"\n❌ Common errors:")
        for error, count in list(report['common_errors'].items())[:3]:
            print(f"   - {error} ({count} times)")

if __name__ == "__main__":
    main()

# Forecasting Analysis Framework

A comprehensive Python framework for analyzing LLM performance on forecasting tasks, developed as part of a thesis project.

## Project Structure

```
src/                          # Main source code package
├── __init__.py              # Package initialization and exports
├── data_processing/         # Dataset preparation and processing
│   ├── __init__.py
│   ├── dataset_preparation.py      # Main dataset parsing and preparation classes
│   ├── advanced_dataset_filters.py # Advanced filtering and feature extraction
│   └── simple_dataset_preparation.py # Basic dataset standardization
├── prompt_engineering/      # Prompt generation and validation
│   ├── __init__.py
│   ├── prompt_engineering.py       # Prompt template generation
│   └── response_validation.py      # Response parsing and validation
├── model_evaluation/        # Model evaluation and metrics
│   ├── __init__.py
│   ├── model_evaluation.py         # Production evaluation framework
│   ├── model_evaluation_demo.py    # Demo with simulated responses
│   ├── comprehensive_model_evaluation.py # Advanced evaluation system
│   └── task_3_complete.py          # Complete Task 3 implementation
├── analysis/               # Analysis and scoring modules
│   ├── __init__.py
│   ├── sureness_extractor.py       # Confidence/sureness analysis
│   ├── usefulness_extractor.py     # Rationale usefulness scoring
│   ├── correctness_analysis.py     # Prediction correctness analysis
│   ├── metric_correlation_analysis.py # Correlation analysis
│   ├── pearson_analysis_report.py  # Pearson correlation reporting
│   ├── evaluation_rationale_analysis.py # HintEval-based analysis
│   ├── surface_rationale_analysis.py # Surface-level text analysis
│   └── interesting_cases_extractor.py # Notable case extraction
└── utils/                  # Utility modules
    ├── __init__.py
    ├── logging_config.py           # Logging configuration
    ├── file_utils.py              # File management utilities
    └── config_loader.py           # Configuration loading

scripts/                    # Executable scripts and demos
├── demo_dataset_preparation.py    # Dataset preparation demo
├── full_pipeline_demo.py          # Complete pipeline demonstration
├── model_evaluation_test.py       # Quick evaluation test
├── advanced_modal_analysis.py     # Advanced modal analysis
├── analyze_interesting_cases.py   # Interesting cases analysis
├── create_sureness_plots.py       # Sureness visualization
├── sureness_summary_analysis.py   # Sureness summary
├── check_openai_model_access.py   # API access verification
├── data_entry.py                  # Data entry utilities
├── evaluation.py                  # General evaluation script
└── llm_rationale_evaluation.py    # LLM-based evaluation

tests/                      # Test modules
├── test_sureness.py               # Sureness extractor tests
└── debug_conditional.py          # Conditional logic debugging

config/                     # Configuration files
└── default.json                  # Default configuration

docs/                       # Documentation
datasets/                   # Dataset storage
Outputs/                    # Analysis outputs and plots
Models/                     # Model configurations
HintEval/                   # HintEval submodule
```

## Key Features

### 1. Data Processing (`src/data_processing/`)
- **Dataset Preparation**: Parse multiple forecasting dataset formats (Metaculus, AutoCast, ForecastQA)
- **Advanced Filtering**: Temporal filtering, linguistic feature extraction, quality validation
- **Standardization**: Unified dataset format with comprehensive metadata

### 2. Prompt Engineering (`src/prompt_engineering/`)
- **Template System**: Multiple prompt templates for different evaluation approaches
- **Response Validation**: Automatic parsing and validation of model responses
- **JSON Handling**: Robust JSON extraction and error recovery

### 3. Model Evaluation (`src/model_evaluation/`)
- **Multi-Model Support**: Evaluate DeepSeek-R1, Llama variants, GPT-4
- **Comprehensive Metrics**: Accuracy, precision, recall, F1-score
- **LLM-as-Judge**: Human-like evaluation of rationale quality
- **Feature-Based Scoring**: Automatic scoring based on linguistic features

### 4. Analysis (`src/analysis/`)
- **Sureness Extraction**: Confidence scoring from model rationales
- **Usefulness Analysis**: Rationale quality assessment
- **Correlation Analysis**: Statistical relationships between metrics
- **Interesting Cases**: Automatic extraction of notable predictions

### 5. Utilities (`src/utils/`)
- **Logging**: Standardized logging configuration
- **File Management**: Utilities for data handling and backups
- **Configuration**: Flexible configuration management

## Usage Examples

### Basic Usage

```python
from src import (
    DatasetParser, 
    PromptEngineer, 
    ModelEvaluator, 
    SurenessExtractor
)

# Load and process dataset
parser = DatasetParser()
records = parser.parse_forecastqa("data.json")

# Generate prompts
engineer = PromptEngineer()
prompts = engineer.generate_prompt_variants(dataset_df)

# Evaluate models
evaluator = ModelEvaluator()
results = evaluator.run_model_evaluation("gpt-4", prompts)

# Analyze sureness
extractor = SurenessExtractor()
sureness_scores = extractor.process_csv_data("results.csv")
```

### Complete Evaluation Pipeline

```python
from src.model_evaluation import ModelEvaluationFramework

# Run complete Task 3 evaluation
framework = ModelEvaluationFramework()
framework.run_complete_evaluation()
```

## Configuration

The framework uses JSON configuration files stored in `config/`. Default settings are in `config/default.json`.

Key configuration sections:
- `data_processing`: Dataset handling settings
- `model_evaluation`: Model evaluation parameters  
- `analysis`: Analysis thresholds and settings
- `logging`: Logging configuration

## Requirements

Core dependencies:
- pandas, numpy: Data manipulation
- scikit-learn: Machine learning metrics
- scipy: Statistical analysis
- matplotlib, seaborn: Visualization
- aiohttp: Async HTTP requests (for model APIs)

## Development

The project follows Python best practices:
- Modular package structure
- Type hints where applicable
- Comprehensive logging
- Configuration-driven behavior
- Separation of concerns

## Task 3 Implementation

The complete Task 3 implementation is available in `src/model_evaluation/task_3_complete.py`:

- **Task 3.1**: Multi-model forecasting across 4 models
- **Task 3.2**: Comprehensive metrics collection (accuracy, F1, rationale scores)
- **Task 3.3**: LLM-as-judge vs feature-based comparison
- **Task 3.4**: Pearson/Spearman correlation analysis

Results demonstrate successful completion of all requirements with comprehensive evaluation framework.

## API keys and secrets

Do not hardcode API keys in source files. Use environment variables instead.

Together AI
- Variable: TOGETHER_API_KEY
- Windows cmd.exe: set TOGETHER_API_KEY=your_actual_key_here
- Windows PowerShell: $env:TOGETHER_API_KEY="your_actual_key_here"

OpenAI
- Variable: OPENAI_API_KEY
- Windows cmd.exe: set OPENAI_API_KEY=your_actual_key_here
- Windows PowerShell: $env:OPENAI_API_KEY="your_actual_key_here"

Notes
- Some older scripts previously contained hardcoded keys; these have been removed.
- If a script errors that a key is missing, set the corresponding environment variable and rerun.

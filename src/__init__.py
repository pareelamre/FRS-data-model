"""
Forecasting Analysis Framework

A comprehensive framework for analyzing LLM performance on forecasting tasks.
"""

# Import main modules
from . import data_processing
from . import prompt_engineering  
from . import model_evaluation
from . import analysis
from . import utils

# Import commonly used classes for convenience
from .data_processing import DatasetParser, DatasetUnifier, AdvancedDatasetFilters
from .prompt_engineering import PromptEngineer, ResponseValidator
from .model_evaluation import ModelEvaluationFramework
from .analysis import SurenessExtractor, InterestingCasesExtractor
from .utils import FileManager, ConfigLoader, setup_logging

__version__ = "1.0.0"
__author__ = "PareeL"
__email__ = "pareel_hareshkumar.amre@mailbox.tu-dresden.de"

__all__ = [
    # Modules
    "data_processing",
    "prompt_engineering", 
    "model_evaluation",
    "analysis",
    "utils",
    
    # Common classes
    "DatasetParser",
    "DatasetUnifier", 
    "AdvancedDatasetFilters",
    "PromptEngineer",
    "ResponseValidator",
    "ModelEvaluationFramework",
    "SurenessExtractor",
    "InterestingCasesExtractor",
    "FileManager",
    "ConfigLoader",
    "setup_logging"
]

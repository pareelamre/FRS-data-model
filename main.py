#!/usr/bin/env python3
"""
Main Entry Point for Forecasting Analysis Framework

This script demonstrates the organized structure and provides easy access
to the main functionality of the framework.
"""

import sys
import argparse
from pathlib import Path

# Add src to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from src import setup_logging, ConfigLoader
from src.model_evaluation import ModelEvaluationFramework
from src.data_processing import DatasetUnifier
from src.analysis import SurenessExtractor
from src.utils import FileManager


def main():
    """Main entry point with command-line interface."""
    
    parser = argparse.ArgumentParser(
        description="Forecasting Analysis Framework - LLM Performance Evaluation"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Task 3 complete evaluation
    task3_parser = subparsers.add_parser('task3', help='Run complete Task 3 evaluation')
    task3_parser.add_argument('--output-dir', default='datasets', 
                             help='Output directory for results')
    
    # Dataset preparation
    data_parser = subparsers.add_parser('prepare-data', help='Prepare and process datasets')
    data_parser.add_argument('--input-dir', default='datasets/raw',
                            help='Input directory with raw datasets')
    data_parser.add_argument('--output-dir', default='datasets/processed',
                            help='Output directory for processed datasets')
    
    # Sureness analysis
    sureness_parser = subparsers.add_parser('sureness', help='Extract sureness scores')
    sureness_parser.add_argument('--input-file', required=True,
                                help='CSV file with model responses')
    sureness_parser.add_argument('--output-dir', default='Outputs/Sureness',
                                help='Output directory for sureness analysis')
    
    # Configuration management
    config_parser = subparsers.add_parser('config', help='Manage configuration')
    config_parser.add_argument('--show', action='store_true',
                              help='Show current configuration')
    config_parser.add_argument('--reset', action='store_true',
                              help='Reset to default configuration')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging()
    logger.info("Starting Forecasting Analysis Framework")
    
    # Load configuration
    config_loader = ConfigLoader()
    
    try:
        config = config_loader.load_config("default")
        logger.info("Configuration loaded successfully")
    except FileNotFoundError:
        logger.warning("No configuration found, using defaults")
        config = config_loader.get_default_config()
        config_loader.save_config(config, "default")
    
    # Execute commands
    if args.command == 'task3':
        run_task3_evaluation(args, config, logger)
    elif args.command == 'prepare-data':
        prepare_datasets(args, config, logger)
    elif args.command == 'sureness':
        analyze_sureness(args, config, logger)
    elif args.command == 'config':
        manage_configuration(args, config_loader, logger)
    else:
        parser.print_help()
        print("\nAvailable commands:")
        print("  task3       - Run complete Task 3 model evaluation")
        print("  prepare-data - Prepare and process datasets")
        print("  sureness    - Extract sureness scores from responses")
        print("  config      - Manage framework configuration")


def run_task3_evaluation(args, config, logger):
    """Run complete Task 3 evaluation."""
    logger.info("Starting Task 3 Complete Evaluation")
    
    try:
        framework = ModelEvaluationFramework()
        framework.run_complete_evaluation()
        logger.info("Task 3 evaluation completed successfully")
        
        print("\n✅ Task 3 Evaluation Complete!")
        print("Results available in:")
        print("  - datasets/evaluation_results/")
        print("  - Outputs/Task3_Evaluation/")
        
    except Exception as e:
        logger.error(f"Task 3 evaluation failed: {e}")
        print(f"❌ Task 3 evaluation failed: {e}")


def prepare_datasets(args, config, logger):
    """Prepare and process datasets."""
    logger.info("Starting dataset preparation")
    
    try:
        # Create file manager for dataset handling
        file_manager = FileManager()
        
        # Ensure directories exist
        input_dir = file_manager.ensure_directory(args.input_dir)
        output_dir = file_manager.ensure_directory(args.output_dir)
        
        # Initialize dataset unifier
        unifier = DatasetUnifier(output_dir=str(output_dir))
        
        logger.info(f"Dataset preparation completed")
        print(f"✅ Dataset preparation completed!")
        print(f"Input: {input_dir}")
        print(f"Output: {output_dir}")
        
    except Exception as e:
        logger.error(f"Dataset preparation failed: {e}")
        print(f"❌ Dataset preparation failed: {e}")


def analyze_sureness(args, config, logger):
    """Analyze sureness scores from model responses."""
    logger.info("Starting sureness analysis")
    
    try:
        # Initialize sureness extractor
        extractor = SurenessExtractor()
        
        # Process CSV file
        df = extractor.process_csv_data(args.input_file)
        
        # Create visualizations
        file_manager = FileManager()
        output_dir = file_manager.ensure_directory(args.output_dir)
        
        from src.analysis.sureness_extractor import create_sureness_visualizations
        create_sureness_visualizations(df, str(output_dir))
        
        logger.info("Sureness analysis completed")
        print("✅ Sureness analysis completed!")
        print(f"Results saved to: {output_dir}")
        
    except Exception as e:
        logger.error(f"Sureness analysis failed: {e}")
        print(f"❌ Sureness analysis failed: {e}")


def manage_configuration(args, config_loader, logger):
    """Manage framework configuration."""
    
    if args.show:
        try:
            config = config_loader.load_config("default")
            print("Current Configuration:")
            print("=" * 50)
            import json
            print(json.dumps(config, indent=2))
        except Exception as e:
            print(f"❌ Failed to load configuration: {e}")
    
    elif args.reset:
        try:
            default_config = config_loader.get_default_config()
            config_loader.save_config(default_config, "default")
            print("✅ Configuration reset to defaults")
            logger.info("Configuration reset to defaults")
        except Exception as e:
            print(f"❌ Failed to reset configuration: {e}")
    
    else:
        print("Use --show to view current configuration")
        print("Use --reset to reset to defaults")


if __name__ == "__main__":
    main()

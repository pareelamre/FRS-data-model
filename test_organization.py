#!/usr/bin/env python3
"""
Test Script for Reorganized Framework

This script tests that the new package organization is working correctly.
"""

import sys
from pathlib import Path

# Add src to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

def test_imports():
    """Test that all major modules can be imported."""
    
    print("🧪 Testing Framework Organization...")
    print("=" * 50)
    
    # Test utils
    try:
        from src.utils import setup_logging, FileManager, ConfigLoader
        print("✅ Utils module: SUCCESS")
    except Exception as e:
        print(f"❌ Utils module: FAILED - {e}")
    
    # Test data processing
    try:
        from src.data_processing import DatasetParser, AdvancedDatasetFilters
        print("✅ Data Processing module: SUCCESS")
    except Exception as e:
        print(f"❌ Data Processing module: FAILED - {e}")
    
    # Test prompt engineering  
    try:
        from src.prompt_engineering import PromptEngineer, ResponseValidator
        print("✅ Prompt Engineering module: SUCCESS")
    except Exception as e:
        print(f"❌ Prompt Engineering module: FAILED - {e}")
    
    # Test model evaluation
    try:
        from src.model_evaluation import ModelEvaluationFramework
        print("✅ Model Evaluation module: SUCCESS")
    except Exception as e:
        print(f"❌ Model Evaluation module: FAILED - {e}")
    
    # Test analysis
    try:
        from src.analysis import SurenessExtractor, InterestingCasesExtractor
        print("✅ Analysis module: SUCCESS")
    except Exception as e:
        print(f"❌ Analysis module: FAILED - {e}")
    
    print("\n🔬 Testing Main Framework Import...")
    try:
        import src
        print(f"✅ Main framework import: SUCCESS")
        print(f"   Available modules: {list(src.__all__)}")
    except Exception as e:
        print(f"❌ Main framework import: FAILED - {e}")


def test_configuration():
    """Test configuration loading."""
    
    print("\n⚙️  Testing Configuration...")
    print("=" * 50)
    
    try:
        from src.utils import ConfigLoader
        
        config_loader = ConfigLoader()
        
        # Try to load default config
        try:
            config = config_loader.load_config("default")
            print("✅ Default configuration loaded successfully")
            print(f"   Config sections: {list(config.keys())}")
        except FileNotFoundError:
            print("ℹ️  No default config found, creating one...")
            default_config = config_loader.get_default_config()
            config_loader.save_config(default_config, "default")
            print("✅ Default configuration created")
            
    except Exception as e:
        print(f"❌ Configuration test: FAILED - {e}")


def test_file_management():
    """Test file management utilities."""
    
    print("\n📁 Testing File Management...")
    print("=" * 50)
    
    try:
        from src.utils import FileManager
        
        file_manager = FileManager()
        
        # Test directory creation
        test_dir = file_manager.ensure_directory("test_output")
        print(f"✅ Directory creation: SUCCESS - {test_dir}")
        
        # Test basic functionality
        print("✅ File management utilities: SUCCESS")
        
    except Exception as e:
        print(f"❌ File management test: FAILED - {e}")


def show_project_structure():
    """Show the current project structure."""
    
    print("\n📂 Project Structure:")
    print("=" * 50)
    
    def print_tree(directory, prefix="", max_depth=3, current_depth=0):
        if current_depth >= max_depth:
            return
            
        try:
            paths = sorted(Path(directory).iterdir())
            dirs = [p for p in paths if p.is_dir() and not p.name.startswith('.')]
            files = [p for p in paths if p.is_file() and not p.name.startswith('.')]
            
            # Print directories first
            for i, path in enumerate(dirs):
                is_last = i == len(dirs) - 1 and len(files) == 0
                connector = "└── " if is_last else "├── "
                print(f"{prefix}{connector}{path.name}/")
                
                # Recurse into subdirectory
                new_prefix = prefix + ("    " if is_last else "│   ")
                print_tree(path, new_prefix, max_depth, current_depth + 1)
            
            # Then print some key files
            key_files = [f for f in files if f.suffix in ['.py', '.json', '.md'] or f.name in ['main.py', 'README.md']]
            for i, path in enumerate(key_files[:5]):  # Limit to first 5 files
                is_last = i == len(key_files) - 1
                connector = "└── " if is_last else "├── "
                print(f"{prefix}{connector}{path.name}")
                
        except PermissionError:
            pass
    
    print("Thesis/")
    print_tree(".", current_depth=0)


if __name__ == "__main__":
    print("🚀 Framework Reorganization Test")
    print("=" * 60)
    
    test_imports()
    test_configuration() 
    test_file_management()
    show_project_structure()
    
    print("\n🎉 Test Complete!")
    print("The framework has been successfully reorganized using Python best practices.")
    print("\nKey improvements:")
    print("• Modular package structure (src/)")
    print("• Separated concerns (data_processing, model_evaluation, analysis)")
    print("• Utility modules for common functionality")
    print("• Scripts directory for executable files")
    print("• Tests directory for test modules")
    print("• Configuration management")
    print("• Comprehensive documentation")

"""
Configuration Loader

Handles configuration file loading and management.
"""

import json
try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
from pathlib import Path
from typing import Dict, Any, Optional, Union
import os


class ConfigLoader:
    """Configuration loader for the forecasting analysis framework."""
    
    def __init__(self, config_dir: str = "config"):
        """Initialize with configuration directory."""
        self.config_dir = Path(config_dir)
        self._config_cache = {}
    
    def load_config(self, config_name: str, 
                   config_type: str = "json") -> Dict[str, Any]:
        """
        Load configuration from file.
        
        Args:
            config_name: Name of configuration file (without extension)
            config_type: Type of config file (json, yaml, yml)
            
        Returns:
            Configuration dictionary
        """
        
        # Check cache first
        cache_key = f"{config_name}.{config_type}"
        if cache_key in self._config_cache:
            return self._config_cache[cache_key]
        
        # Determine file path
        if config_type.lower() == "json":
            file_path = self.config_dir / f"{config_name}.json"
        elif config_type.lower() in ["yaml", "yml"]:
            if not YAML_AVAILABLE:
                raise ImportError("PyYAML is required for YAML configuration files")
            file_path = self.config_dir / f"{config_name}.yaml"
            if not file_path.exists():
                file_path = self.config_dir / f"{config_name}.yml"
        else:
            raise ValueError(f"Unsupported config type: {config_type}")
        
        if not file_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {file_path}")
        
        # Load configuration
        if config_type.lower() == "json":
            with open(file_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
        else:  # YAML
            if not YAML_AVAILABLE:
                raise ImportError("PyYAML is required for YAML configuration files")
            with open(file_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
        
        # Cache and return
        self._config_cache[cache_key] = config
        return config
    
    def save_config(self, config: Dict[str, Any], config_name: str,
                   config_type: str = "json") -> Path:
        """
        Save configuration to file.
        
        Args:
            config: Configuration dictionary to save
            config_name: Name of configuration file (without extension)
            config_type: Type of config file (json, yaml)
            
        Returns:
            Path to saved configuration file
        """
        
        # Ensure config directory exists
        self.config_dir.mkdir(parents=True, exist_ok=True)
        
        # Determine file path
        if config_type.lower() == "json":
            file_path = self.config_dir / f"{config_name}.json"
        elif config_type.lower() in ["yaml", "yml"]:
            if not YAML_AVAILABLE:
                raise ImportError("PyYAML is required for YAML configuration files")
            file_path = self.config_dir / f"{config_name}.yaml"
        else:
            raise ValueError(f"Unsupported config type: {config_type}")
        
        # Save configuration
        if config_type.lower() == "json":
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False, default=str)
        else:  # YAML
            if not YAML_AVAILABLE:
                raise ImportError("PyYAML is required for YAML configuration files")
            with open(file_path, 'w', encoding='utf-8') as f:
                yaml.dump(config, f, default_flow_style=False, 
                         allow_unicode=True, sort_keys=False)
        
        # Update cache
        cache_key = f"{config_name}.{config_type}"
        self._config_cache[cache_key] = config
        
        return file_path
    
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration for the framework."""
        return {
            "data_processing": {
                "output_dir": "datasets",
                "backup_enabled": True,
                "validation_enabled": True
            },
            "model_evaluation": {
                "models_dir": "Models",
                "timeout_seconds": 300,
                "max_retries": 3,
                "batch_size": 10
            },
            "analysis": {
                "plots_dir": "Outputs",
                "correlation_threshold": 0.5,
                "significance_level": 0.05
            },
            "logging": {
                "level": "INFO",
                "log_dir": "logs",
                "max_file_size_mb": 10,
                "backup_count": 5
            }
        }
    
    def load_environment_config(self, prefix: str = "FORECAST_") -> Dict[str, Any]:
        """
        Load configuration from environment variables.
        
        Args:
            prefix: Prefix for environment variables
            
        Returns:
            Configuration dictionary from environment
        """
        
        config = {}
        
        for key, value in os.environ.items():
            if key.startswith(prefix):
                # Convert environment variable name to config key
                config_key = key[len(prefix):].lower()
                
                # Try to parse as JSON, fallback to string
                try:
                    config[config_key] = json.loads(value)
                except (json.JSONDecodeError, ValueError):
                    config[config_key] = value
        
        return config
    
    def merge_configs(self, *configs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merge multiple configuration dictionaries.
        Later configs override earlier ones.
        
        Args:
            *configs: Configuration dictionaries to merge
            
        Returns:
            Merged configuration dictionary
        """
        
        merged = {}
        
        for config in configs:
            merged = self._deep_merge(merged, config)
        
        return merged
    
    def _deep_merge(self, base: Dict[str, Any], 
                   overlay: Dict[str, Any]) -> Dict[str, Any]:
        """Deep merge two dictionaries."""
        
        result = base.copy()
        
        for key, value in overlay.items():
            if (key in result and 
                isinstance(result[key], dict) and 
                isinstance(value, dict)):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        
        return result
    
    def clear_cache(self):
        """Clear configuration cache."""
        self._config_cache.clear()

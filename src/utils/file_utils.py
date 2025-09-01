"""
File Management Utilities

Provides file and directory management functions.
"""

import os
import json
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, Union
import shutil
from datetime import datetime


class FileManager:
    """File management utilities for the forecasting analysis framework."""
    
    def __init__(self, base_dir: str = "."):
        """Initialize with base directory."""
        self.base_dir = Path(base_dir)
        
    def ensure_directory(self, dir_path: Union[str, Path]) -> Path:
        """Ensure a directory exists, create if it doesn't."""
        path = Path(dir_path)
        if not path.is_absolute():
            path = self.base_dir / path
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    def save_json(self, data: Dict[str, Any], file_path: Union[str, Path]) -> Path:
        """Save data as JSON file."""
        path = Path(file_path)
        if not path.is_absolute():
            path = self.base_dir / path
        
        # Ensure parent directory exists
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        
        return path
    
    def load_json(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """Load data from JSON file."""
        path = Path(file_path)
        if not path.is_absolute():
            path = self.base_dir / path
            
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def save_dataframe(self, df: pd.DataFrame, file_path: Union[str, Path], 
                      format: str = "csv") -> Path:
        """Save DataFrame to file."""
        path = Path(file_path)
        if not path.is_absolute():
            path = self.base_dir / path
            
        # Ensure parent directory exists
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if format.lower() == "csv":
            df.to_csv(path, index=False)
        elif format.lower() == "excel":
            df.to_excel(path, index=False)
        elif format.lower() == "parquet":
            df.to_parquet(path, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        return path
    
    def load_dataframe(self, file_path: Union[str, Path], 
                      format: Optional[str] = None) -> pd.DataFrame:
        """Load DataFrame from file."""
        path = Path(file_path)
        if not path.is_absolute():
            path = self.base_dir / path
        
        # Auto-detect format if not specified
        if format is None:
            format = path.suffix.lower().lstrip('.')
        
        if format == "csv":
            return pd.read_csv(path)
        elif format in ["xlsx", "xls", "excel"]:
            return pd.read_excel(path)
        elif format == "parquet":
            return pd.read_parquet(path)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def backup_file(self, file_path: Union[str, Path], 
                   backup_dir: str = "backups") -> Path:
        """Create a timestamped backup of a file."""
        path = Path(file_path)
        if not path.is_absolute():
            path = self.base_dir / path
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        # Create backup directory
        backup_path = self.ensure_directory(backup_dir)
        
        # Generate backup filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = f"{path.stem}_{timestamp}{path.suffix}"
        backup_file = backup_path / backup_name
        
        # Copy file to backup location
        shutil.copy2(path, backup_file)
        
        return backup_file
    
    def cleanup_old_files(self, directory: Union[str, Path], 
                         pattern: str = "*", days_old: int = 30) -> int:
        """Remove files older than specified days."""
        dir_path = Path(directory)
        if not dir_path.is_absolute():
            dir_path = self.base_dir / dir_path
        
        if not dir_path.exists():
            return 0
        
        from datetime import timedelta
        cutoff_time = datetime.now() - timedelta(days=days_old)
        
        removed_count = 0
        for file_path in dir_path.glob(pattern):
            if file_path.is_file():
                file_time = datetime.fromtimestamp(file_path.stat().st_mtime)
                if file_time < cutoff_time:
                    file_path.unlink()
                    removed_count += 1
        
        return removed_count
    
    def get_file_info(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """Get comprehensive file information."""
        path = Path(file_path)
        if not path.is_absolute():
            path = self.base_dir / path
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        stat = path.stat()
        return {
            "name": path.name,
            "size_bytes": stat.st_size,
            "size_mb": round(stat.st_size / (1024 * 1024), 2),
            "created": datetime.fromtimestamp(stat.st_ctime),
            "modified": datetime.fromtimestamp(stat.st_mtime),
            "extension": path.suffix,
            "is_file": path.is_file(),
            "is_directory": path.is_dir(),
            "absolute_path": str(path.absolute())
        }

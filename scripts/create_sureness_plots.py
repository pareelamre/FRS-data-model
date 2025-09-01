"""
Generate sureness visualizations from existing CSV
"""

import pandas as pd
from sureness_extractor import create_sureness_visualizations

def main():
    print("📈 Generating Sureness Visualizations")
    
    # Load the CSV with sureness data
    df = pd.read_csv('combined_with_sureness.csv')
    print(f"✅ Loaded {len(df)} rows with sureness data")
    
    # Create visualizations
    output_dir = 'Outputs/Sureness'
    create_sureness_visualizations(df, output_dir)
    
    print(f"✅ Visualizations created in {output_dir}")

if __name__ == "__main__":
    main()

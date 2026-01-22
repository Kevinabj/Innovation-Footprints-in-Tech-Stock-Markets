"""
Generate All Tech Company Data
==============================

This master script runs all tech company data generation scripts:
1. Technology companies ranked by market cap
2. Top 25 innovation companies
3. Tech company relationships network

Output Directory: data/nvidia_event_exports/

Usage:
    python src/scripts/generate_all_tech_data.py

Or run individual scripts:
    python src/scripts/tech_com/generate_tech_companies_ranked.py
    python src/scripts/tech_com/generate_innovation_companies.py
    python src/scripts/tech_com/generate_tech_relationships.py

Requirements:
    - pandas
    - yfinance
"""

import subprocess
import sys
from pathlib import Path


def run_script(script_name: str) -> bool:
    """
    Run a Python script and return success status.
    
    Parameters:
    -----------
    script_name : str
        Name of the script file (without path)
        
    Returns:
    --------
    bool : True if successful, False otherwise
    """
    script_path = Path(__file__).parent / script_name
    
    print("\n" + "=" * 80)
    print(f"RUNNING: {script_name}")
    print("=" * 80)
    
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            check=True,
            capture_output=False
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running {script_name}: {e}")
        return False


def main():
    """Run all tech data generation scripts."""
    
    print("=" * 80)
    print("TECH COMPANY DATA GENERATION - MASTER SCRIPT")
    print("=" * 80)
    print("\nThis will generate the following CSV files:")
    print("  1. 13_technology_companies_ranked.csv - All tech companies by market cap")
    print("  2. 14_top25_innovation_companies.csv - Top 25 innovation companies")
    print("  3. 15_tech_company_relationships.csv - Business relationships network")
    print("  4. 16_innovation_companies_relationships.csv - Top 25 innovation relationships")
    print("\nOutput directory: data/nvidia_event_exports/")
    
    scripts = [
        'generate_tech_companies_ranked.py',
        'generate_innovation_companies.py',
        'generate_tech_relationships.py',
        'generate_innovation_relationships.py'
    ]
    
    results = {}
    for script in scripts:
        results[script] = run_script(script)
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    for script, success in results.items():
        status = "✅ Success" if success else "❌ Failed"
        print(f"  {script}: {status}")
    
    successful = sum(results.values())
    print(f"\n  Total: {successful}/{len(scripts)} scripts completed successfully")
    print("=" * 80)
    
    if successful == len(scripts):
        print("\n🎉 All data generated successfully!")
        print("\nGenerated files:")
        print("  - data/nvidia_event_exports/13_technology_companies_ranked.csv")
        print("  - data/nvidia_event_exports/14_top25_innovation_companies.csv")
        print("  - data/nvidia_event_exports/15_tech_company_relationships.csv")
        print("  - data/nvidia_event_exports/16_innovation_companies_relationships.csv")
    
    return successful == len(scripts)


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)


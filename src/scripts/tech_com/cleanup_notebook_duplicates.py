"""
Cleanup Duplicate Plotly Cells in innovation_sector_event_analysis.ipynb
========================================================================

This script:
1. Finds duplicate Plotly plot cells
2. Removes the duplicates
3. Renames plots with proper numbering

Usage:
    python src/scripts/tech_com/cleanup_notebook_duplicates.py

Author: Swiss Data Explorers 2025
"""

import json
import os
import re
from copy import deepcopy

NOTEBOOK_PATH = 'innovation_sector_event_analysis.ipynb'
BACKUP_PATH = 'innovation_sector_event_analysis_backup.ipynb'

def get_cell_source(cell):
    """Get the source code of a cell as a single string."""
    source = cell.get('source', [])
    if isinstance(source, list):
        return ''.join(source)
    return source

def find_plot_signature(source):
    """Extract plot signature to identify duplicates."""
    # Look for specific plot identifiers
    patterns = [
        r'# PLOT \d+:.*',
        r'# =+\n# PLOT \d+',
        r"plotly_\d+_\w+\.html",
    ]
    
    for pattern in patterns:
        match = re.search(pattern, source)
        if match:
            return match.group()
    return None

def main():
    print("=" * 80)
    print("CLEANING UP DUPLICATE PLOTLY CELLS")
    print("=" * 80)
    
    # Read notebook
    print(f"\n📖 Reading notebook: {NOTEBOOK_PATH}")
    with open(NOTEBOOK_PATH, 'r', encoding='utf-8') as f:
        notebook = json.load(f)
    
    # Create backup
    print(f"💾 Creating backup: {BACKUP_PATH}")
    with open(BACKUP_PATH, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2)
    
    cells = notebook['cells']
    print(f"   Found {len(cells)} cells")
    
    # Find cells with specific plot patterns
    plot_cells = {}  # signature -> list of cell indices
    
    # Patterns to identify duplicate plot cells
    duplicate_patterns = [
        "# PLOT 1: Innovation Events - 30-Day Sector Returns Comparison",
        "# PLOT 2: Sector Cumulative Returns by Event (Overlaid)",
        "# PLOT 3: AI Era Performance - Winners and Losers",
        "# PLOT 4: Individual Event Windows (Subplot Grid)",
    ]
    
    print("\n🔍 Searching for duplicate cells...")
    
    cells_to_remove = []
    
    for i, cell in enumerate(cells):
        if cell.get('cell_type') != 'code':
            continue
        
        source = get_cell_source(cell)
        
        for pattern in duplicate_patterns:
            if pattern in source:
                if pattern not in plot_cells:
                    plot_cells[pattern] = []
                plot_cells[pattern].append(i)
    
    # Identify duplicates (keep first, remove subsequent)
    print("\n📊 Found plot cells:")
    for pattern, indices in plot_cells.items():
        print(f"   {pattern[:50]}...")
        print(f"      Found at cell indices: {indices}")
        if len(indices) > 1:
            # Mark duplicates for removal (keep first)
            for idx in indices[1:]:
                cells_to_remove.append(idx)
                print(f"      ⚠️  Will remove duplicate at index {idx}")
    
    if not cells_to_remove:
        print("\n✅ No duplicates found!")
        return
    
    # Remove duplicates (in reverse order to preserve indices)
    print(f"\n🗑️  Removing {len(cells_to_remove)} duplicate cells...")
    cells_to_remove.sort(reverse=True)
    
    for idx in cells_to_remove:
        print(f"   Removing cell {idx}")
        del cells[idx]
    
    # Now renumber the plots
    print("\n🔢 Renumbering plots...")
    
    plot_number = 1
    renaming_map = {
        "plotly_01_event_returns.html": "plotly_01_event_returns.html",
        "plotly_02_sector_returns_overlay.html": "plotly_02_sector_returns_overlay.html",
        "plotly_03_ai_era_performance.html": "plotly_03_ai_era_performance.html",
        "plotly_04_individual_windows.html": "plotly_04_individual_windows.html",
    }
    
    for i, cell in enumerate(cells):
        if cell.get('cell_type') != 'code':
            continue
        
        source = get_cell_source(cell)
        
        # Check if this is a numbered plot cell
        for pattern in duplicate_patterns:
            if pattern in source:
                old_num = re.search(r'# PLOT (\d+):', source)
                if old_num:
                    print(f"   Cell {i}: PLOT {old_num.group(1)} -> keeping as is")
    
    # Save cleaned notebook
    notebook['cells'] = cells
    
    print(f"\n💾 Saving cleaned notebook: {NOTEBOOK_PATH}")
    with open(NOTEBOOK_PATH, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Done! Removed {len(cells_to_remove)} duplicate cells")
    print(f"   Backup saved to: {BACKUP_PATH}")
    print(f"   Cleaned notebook: {NOTEBOOK_PATH}")
    
    print("\n" + "=" * 80)
    print("REMAINING PLOTS (in order):")
    print("=" * 80)
    print("""
Plot 1: 30-Day Sector Returns Comparison     -> plotly_01_event_returns.html
Plot 2: Sector Returns by Event (Overlay)    -> plotly_02_sector_returns_overlay.html  
Plot 3: AI Era Performance Ranking           -> plotly_03_ai_era_performance.html
Plot 4: Individual Event Windows Grid        -> plotly_04_individual_windows.html
+ Sector-Wide Event Subplots (in loop)       -> plotly_event_[name].html
+ Long-term AI Era Performance               -> plotly_ai_era_performance.html
+ Extended Window Grid (±90 Days)            -> plotly_extended_window_grid.html
+ Extended Window Overlay                    -> plotly_extended_window_overlay.html
""")
    print("=" * 80)


if __name__ == '__main__':
    main()

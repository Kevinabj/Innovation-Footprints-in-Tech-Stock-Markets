import pandas as pd
from pathlib import Path

# --- Paths (relative to project root) ---
ROOT = Path(__file__).resolve().parents[2]          # .../ada-2025-project-swissdataexplorers2025
DATA_DIR = ROOT / "src" / "data"

input_file = DATA_DIR / "06_normalized_price_comparison.csv"
output_file = DATA_DIR / "06_normalized_price_flourish.csv"

print(f"Reading: {input_file}")

df = pd.read_csv(input_file)

# Keep only needed columns
df_small = df[["Event", "Domain", "Day", "Normalized_Price"]]

# Pivot: rows = Event, columns = Day, values = Normalized_Price
wide = df_small.pivot(index="Event", columns="Day", values="Normalized_Price")

# Sort day columns from -30 to +30
wide = wide.reindex(sorted(wide.columns), axis=1)

# Add Domain back as a separate column
domains = df_small[["Event", "Domain"]].drop_duplicates("Event")
wide = wide.merge(domains, on="Event", how="left")

# Order columns: Event, Domain, then all day columns
day_cols = [c for c in wide.columns if isinstance(c, (int, float))]
wide = wide[["Event", "Domain"] + day_cols]

# Remove column index name and save
wide.columns.name = None
output_file.parent.mkdir(parents=True, exist_ok=True)
wide.to_csv(output_file, index=False)

print(f"Saved reshaped CSV to: {output_file}")

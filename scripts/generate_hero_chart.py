#!/usr/bin/env python3
"""Generate hero visualization for README from contract data."""

import pandas as pd
import matplotlib.pyplot as plt
import sys
from pathlib import Path

# Setup
repo_root = Path(__file__).parent.parent
data_file = repo_root / "data" / "cleaned_ground_vehicles.csv"
output = repo_root / "docs" / "assets" / "vendor-concentration.png"

if not data_file.exists():
    print(f"Data file not found: {data_file}", file=sys.stderr)
    sys.exit(1)

output.parent.mkdir(parents=True, exist_ok=True)

# Load and process
df = pd.read_csv(data_file)

# Group by program and calculate vendor concentration
vendor_concentration = df.groupby("program")["normalized_vendor_name"].apply(
    lambda x: (x.value_counts().head(3).sum() / len(x)) * 100
)

# Create chart
fig, ax = plt.subplots(figsize=(10, 6))
programs = vendor_concentration.index
percentages = vendor_concentration.values
colors = ["#2E86AB", "#A23B72", "#F18F01"]

bars = ax.bar(programs, percentages, color=colors[:len(programs)], edgecolor="black", linewidth=1.5)
ax.set_ylabel("Top 3 Vendors as % of Program Spending", fontsize=12, fontweight="bold")
ax.set_xlabel("Program", fontsize=12, fontweight="bold")
ax.set_title("Vendor Concentration Risk: Top 3 Contractors", fontsize=14, fontweight="bold")
ax.set_ylim(0, 100)
ax.grid(axis="y", alpha=0.3, linestyle="--")

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.1f}%",
        ha="center",
        va="bottom",
        fontweight="bold",
        fontsize=11,
    )

plt.tight_layout()
plt.savefig(output, dpi=150, bbox_inches="tight", facecolor="white")
print(f"Chart saved: {output}")

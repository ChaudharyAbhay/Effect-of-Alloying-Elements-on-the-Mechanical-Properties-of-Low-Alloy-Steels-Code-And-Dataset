import os
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
CSV_FILE = "MatNavi Mechanical properties of low-alloy steels.csv"
OUT_DIR = "matnavi_clean_conclusive_graphs"
PLOTS_DIR = os.path.join(OUT_DIR, "plots")
TABLES_DIR = os.path.join(OUT_DIR, "tables")

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (8, 5.5),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

df = pd.read_csv(CSV_FILE)

df.columns = df.columns.str.strip()

rename_map = {
    "Alloy code": "Alloy",
    "C": "C",
    "Si": "Si",
    "Mn": "Mn",
    "P": "P",
    "S": "S",
    "Ni": "Ni",
    "Cr": "Cr",
    "Mo": "Mo",
    "Cu": "Cu",
    "V": "V",
    "Al": "Al",
    "N": "N",
    "Ceq": "Ceq",
    "Nb + Ta": "Nb_Ta",
    "Temperature (°C)": "Temperature_C",
    "0.2% Proof Stress (MPa)": "Yield_MPa",
    "Tensile Strength (MPa)": "UTS_MPa",
    "Elongation (%)": "Elongation_pct",
    "Reduction in Area (%)": "ReductionArea_pct",
}

df = df.rename(columns=rename_map)
for col in df.columns:
    if col != "Alloy":
        df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["Temperature_C", "Yield_MPa", "UTS_MPa", "Elongation_pct", "ReductionArea_pct"])

# Define columns
composition_cols = ["C", "Si", "Mn", "P", "S", "Ni", "Cr", "Mo", "Cu", "V", "Al", "N", "Ceq", "Nb_Ta"]
property_cols = ["Yield_MPa", "UTS_MPa", "Elongation_pct", "ReductionArea_pct"]

# Room-temperature subset: this dataset uses 27 °C as room temperature in many rows.
# We keep <= 50 °C to include all near-room-temperature records.
rt = df[df["Temperature_C"] <= 50].copy()

if rt.empty:
    raise ValueError("No room-temperature data found. Check Temperature_C column.")

# Save cleaned datasets
df.to_csv(os.path.join(TABLES_DIR, "cleaned_full_dataset.csv"), index=False)
rt.to_csv(os.path.join(TABLES_DIR, "room_temperature_dataset.csv"), index=False)

def savefig(name):
    """Save the current matplotlib figure."""
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, name), bbox_inches="tight")
    plt.close()


def add_linear_fit(x, y):
    """Adds a simple linear trendline and returns correlation."""
    data = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(data) < 3 or data["x"].nunique() < 2:
        return np.nan

    r = data["x"].corr(data["y"])
    m, b = np.polyfit(data["x"], data["y"], 1)
    xs = np.linspace(data["x"].min(), data["x"].max(), 100)
    plt.plot(xs, m * xs + b, linestyle="--", linewidth=2, label=f"Linear trend, r={r:.2f}")
    return r


def binned_effect_plot(data, element, target, bins=5, filename=None):
    """
    Better than raw scatter for messy metallurgy data.
    It divides an alloying element into bins and plots mean property value.
    This shows the general trend more clearly.
    """
    temp = data[[element, target]].dropna().copy()

    # Remove elements with almost no variation
    if temp[element].nunique() < 4:
        return None

    # Quantile bins keep similar number of data points per bin
    try:
        temp["bin"] = pd.qcut(temp[element], q=bins, duplicates="drop")
    except ValueError:
        return None

    grouped = temp.groupby("bin", observed=True).agg(
        element_mean=(element, "mean"),
        property_mean=(target, "mean"),
        property_std=(target, "std"),
        count=(target, "count")
    ).reset_index(drop=True)

    if len(grouped) < 2:
        return None

    # Standard error: shows reliability of average
    grouped["sem"] = grouped["property_std"] / np.sqrt(grouped["count"])

    plt.figure()
    plt.errorbar(
        grouped["element_mean"],
        grouped["property_mean"],
        yerr=grouped["sem"],
        marker="o",
        capsize=4,
        linewidth=2
    )
    plt.xlabel(f"{element} content (wt.%)")
    plt.ylabel(pretty_name(target))
    plt.title(f"Effect of {element} on {pretty_name(target)} at room temperature")

    r = temp[element].corr(temp[target])
    plt.text(
        0.02, 0.95,
        f"Pearson r = {r:.2f}\nData shown as binned mean ± standard error",
        transform=plt.gca().transAxes,
        va="top",
        bbox=dict(boxstyle="round", alpha=0.12)
    )

    if filename is None:
        filename = f"binned_{element}_vs_{target}.png"
    savefig(filename)

    return {
        "element": element,
        "property": target,
        "correlation": r,
        "lowest_bin_mean": grouped["property_mean"].iloc[0],
        "highest_bin_mean": grouped["property_mean"].iloc[-1],
        "change_high_minus_low": grouped["property_mean"].iloc[-1] - grouped["property_mean"].iloc[0],
        "n": len(temp)
    }


def pretty_name(col):
    names = {
        "Yield_MPa": "0.2% proof stress / yield strength (MPa)",
        "UTS_MPa": "tensile strength (MPa)",
        "Elongation_pct": "elongation (%)",
        "ReductionArea_pct": "reduction in area (%)",
        "Temperature_C": "temperature (°C)",
        "Ceq": "carbon equivalent",
        "Nb_Ta": "Nb + Ta (wt.%)",
    }
    return names.get(col, col)

plt.figure(figsize=(7, 4.5))
counts = pd.Series({
    "Full dataset": len(df),
    "Room temperature": len(rt),
    "Unique alloys": df["Alloy"].nunique(),
})
plt.bar(counts.index, counts.values)
plt.ylabel("Count")
plt.title("Dataset coverage")
for i, v in enumerate(counts.values):
    plt.text(i, v, str(v), ha="center", va="bottom")
savefig("01_dataset_coverage.png")

# Average properties at each test temperature
temp_summary = df.groupby("Temperature_C")[property_cols].agg(["mean", "std", "count"])
temp_summary.to_csv(os.path.join(TABLES_DIR, "temperature_property_summary.csv"))

for prop in property_cols:
    grouped = df.groupby("Temperature_C")[prop].agg(["mean", "std", "count"]).reset_index()
    grouped["sem"] = grouped["std"] / np.sqrt(grouped["count"])

    plt.figure()
    plt.errorbar(
        grouped["Temperature_C"],
        grouped["mean"],
        yerr=grouped["sem"],
        marker="o",
        capsize=3,
        linewidth=2
    )
    plt.xlabel("Test temperature (°C)")
    plt.ylabel(pretty_name(prop))
    plt.title(f"Effect of test temperature on {pretty_name(prop)}")
    plt.text(
        0.02, 0.95,
        "Mean ± standard error at each temperature",
        transform=plt.gca().transAxes,
        va="top",
        bbox=dict(boxstyle="round", alpha=0.12)
    )
    savefig(f"02_temperature_vs_{prop}.png")

pairs = [
    ("Yield_MPa", "UTS_MPa", "03_yield_vs_uts_room_temperature.png"),
    ("UTS_MPa", "Elongation_pct", "04_uts_vs_elongation_room_temperature.png"),
    ("UTS_MPa", "ReductionArea_pct", "05_uts_vs_reduction_area_room_temperature.png"),
    ("Yield_MPa", "Elongation_pct", "06_yield_vs_elongation_room_temperature.png"),
]

pair_results = []
for xcol, ycol, filename in pairs:
    data = rt[[xcol, ycol]].dropna()
    plt.figure()
    plt.scatter(data[xcol], data[ycol], alpha=0.65, edgecolors="none")
    r = add_linear_fit(data[xcol], data[ycol])
    plt.xlabel(pretty_name(xcol))
    plt.ylabel(pretty_name(ycol))
    plt.title(f"{pretty_name(ycol)} vs {pretty_name(xcol)} at room temperature")
    plt.legend()
    savefig(filename)
    pair_results.append({"x": xcol, "y": ycol, "correlation": r, "n": len(data)})

pd.DataFrame(pair_results).to_csv(os.path.join(TABLES_DIR, "property_pair_correlations_room_temperature.csv"), index=False)

# These are selected because they are metallurgically meaningful for low-alloy steels.
effect_specs = [
    ("C", "Yield_MPa"),
    ("C", "UTS_MPa"),
    ("C", "Elongation_pct"),
    ("Ceq", "Yield_MPa"),
    ("Ceq", "UTS_MPa"),
    ("Mn", "Yield_MPa"),
    ("Cr", "UTS_MPa"),
    ("Mo", "Yield_MPa"),
    ("Ni", "Elongation_pct"),
    ("V", "Yield_MPa"),
    ("Nb_Ta", "Yield_MPa"),
]

effect_results = []
for element, target in effect_specs:
    if element in rt.columns and target in rt.columns:
        res = binned_effect_plot(
            rt,
            element,
            target,
            bins=5,
            filename=f"07_binned_{element}_vs_{target}.png"
        )
        if res is not None:
            effect_results.append(res)

effect_results_df = pd.DataFrame(effect_results)
effect_results_df.to_csv(os.path.join(TABLES_DIR, "binned_composition_effect_summary.csv"), index=False)

corr_cols = composition_cols + property_cols
corr = rt[corr_cols].corr()
corr.to_csv(os.path.join(TABLES_DIR, "room_temperature_correlation_matrix.csv"))

plt.figure(figsize=(10, 8))
plt.imshow(corr, vmin=-1, vmax=1, aspect="auto")
plt.colorbar(label="Pearson correlation coefficient")
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=8)
plt.yticks(range(len(corr.index)), corr.index, fontsize=8)
plt.title("Room-temperature composition-property correlation matrix")
savefig("08_room_temperature_correlation_heatmap.png")

# ============================================================
# 6. COMPOSITION DISTRIBUTIONS
# ============================================================

important_elements = ["C", "Ceq", "Mn", "Cr", "Mo", "Ni", "V", "Nb_Ta"]
for element in important_elements:
    if element in rt.columns and rt[element].nunique() > 2:
        plt.figure()
        plt.hist(rt[element].dropna(), bins=20, edgecolor="black", alpha=0.75)
        plt.xlabel(f"{element} content (wt.%)")
        plt.ylabel("Number of room-temperature records")
        plt.title(f"Distribution of {element} in room-temperature dataset")
        savefig(f"09_distribution_{element}.png")
lines = []
lines.append("CONCLUSION NOTES FROM THE DATASET")
lines.append("=" * 70)
lines.append(f"Total records in dataset: {len(df)}")
lines.append(f"Unique alloys: {df['Alloy'].nunique()}")
lines.append(f"Room-temperature records used for composition-property analysis: {len(rt)}")
lines.append("")
lines.append("Why raw scatter plots looked weird:")
lines.append("- The same alloy is tested at multiple temperatures.")
lines.append("- Strength and ductility change strongly with temperature.")
lines.append("- Composition alone cannot isolate heat-treatment and processing effects.")
lines.append("- Therefore, room-temperature filtering and binned averages give more logical graphs.")
lines.append("")

# Temperature conclusions
lines.append("Temperature effects:")
for prop in property_cols:
    grouped = df.groupby("Temperature_C")[prop].mean()
    first_temp = grouped.index.min()
    last_temp = grouped.index.max()
    change = grouped.loc[last_temp] - grouped.loc[first_temp]
    lines.append(
        f"- {pretty_name(prop)} changes from {grouped.loc[first_temp]:.1f} at {first_temp} °C "
        f"to {grouped.loc[last_temp]:.1f} at {last_temp} °C; change = {change:.1f}."
    )
lines.append("")
# Pair conclusions
lines.append("Room-temperature property relationships:")
for item in pair_results:
    x = pretty_name(item["x"])
    y = pretty_name(item["y"])
    r = item["correlation"]
    if pd.isna(r):
        continue
    if abs(r) >= 0.7:
        strength = "strong"
    elif abs(r) >= 0.4:
        strength = "moderate"
    elif abs(r) >= 0.2:
        strength = "weak"
    else:
        strength = "very weak"
    direction = "positive" if r > 0 else "negative"
    lines.append(f"- {y} vs {x}: {strength} {direction} relation, r = {r:.2f}.")
lines.append("")
# Composition conclusions
lines.append("Binned composition-property observations at room temperature:")
if not effect_results_df.empty:
    for _, row in effect_results_df.iterrows():
        direction = "increases" if row["change_high_minus_low"] > 0 else "decreases"
        lines.append(
            f"- As {row['element']} increases from low to high bins, {pretty_name(row['property'])} "
            f"{direction} by about {abs(row['change_high_minus_low']):.1f} units; r = {row['correlation']:.2f}."
        )
lines.append("")
lines.append("Safe metallurgical conclusion:")
lines.append(
    "The dataset supports broad trends, especially the influence of test temperature and the "
    "strength-ductility tradeoff. Composition-property plots should be interpreted carefully because "
    "low-alloy steel properties also depend on heat treatment, microstructure, prior deformation, and testing condition."
)

report = "\n".join(lines)
with open(os.path.join(OUT_DIR, "conclusion_report.txt"), "w", encoding="utf-8") as f:
    f.write(report)

print(report)
print("\nDone. Graphs saved in:", PLOTS_DIR)
print("Tables saved in:", TABLES_DIR)
print("Conclusion report saved as:", os.path.join(OUT_DIR, "conclusion_report.txt"))

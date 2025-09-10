import os
import time
from math import ceil
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pandas.plotting import scatter_matrix
from matplotlib.ticker import FormatStrFormatter

#############################################
# Global Plot Style
#############################################

sns.set_style("whitegrid")  # clean style for all plots
plt.rcParams["figure.autolayout"] = False  # we'll call tight_layout() explicitly

#############################################
# Logging / Helpers
#############################################

def now_str() -> str:
    """Return a local timestamp string."""
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

def log(msg: str) -> None:
    print(f"[{now_str()}] {msg}")

def ensure_directory(output_dir: str) -> None:
    """Create the output directory if it doesn't exist."""
    if not os.path.exists(output_dir):
        log(f"Creating output directory {output_dir}")
    os.makedirs(output_dir, exist_ok=True)

def find_file(target_name: str, root_dir: str) -> Optional[str]:
    """Recursively locate a file by name under root_dir."""
    log(f"Searching for {target_name} in {root_dir}...")
    for root, _, files in os.walk(root_dir):
        if target_name in files:
            found = os.path.join(root, target_name)
            log(f"Found {target_name} at {found}")
            return found
    log(f"{target_name} not found.")
    return None

#############################################
# Input Schema / Standardization
#############################################

# Known files and their raw column orders (as produced by your sims)
FILE_COLUMNS: Dict[str, List[str]] = {
    # Top-10 aggregate list
    "top_10_return_rates.csv": [
        "Split","Double","Insurance","Surrender","Aggression",
        "Win Rate","Lose Rate","Push Rate","Average Return"
    ],
    # Full across-hands exports (baseline and forget/morph)
    "top_10_strategies_baseline.csv": [
        "Split","Double","Insurance","Surrender","Aggression","Forget_Prob","Morph_Range",
        "Dealer_Upcard","Player_Card1","Player_Card2","Win%","Lose%","Push%","Average_Return"
    ],
    "base_strategy_baseline.csv": [
        "Split","Double","Insurance","Surrender","Aggression","Forget_Prob","Morph_Range",
        "Dealer_Upcard","Player_Card1","Player_Card2","Win%","Lose%","Push%","Average_Return"
    ],
    "top_10_strategies_forget_morph.csv": [
        "Split","Double","Insurance","Surrender","Aggression","Forget_Prob","Morph_Range",
        "Dealer_Upcard","Player_Card1","Player_Card2","Win%","Lose%","Push%","Average_Return"
    ],
    "base_strategy_forget_morph.csv": [
        "Split","Double","Insurance","Surrender","Aggression","Forget_Prob","Morph_Range",
        "Dealer_Upcard","Player_Card1","Player_Card2","Win%","Lose%","Push%","Average_Return"
    ],
    # Additional result types from earlier pipeline
    "base_strategy_baseline.csv": [
        "Split","Double","Insurance","Surrender","Aggression","Forget_Prob","Morph_Range",
        "Dealer_Upcard","Player_Card1","Player_Card2","Win%","Lose%","Push%","Average_Return"
    ],
    "base_strategy_forget_morph.csv": [
        "Split","Double","Insurance","Surrender","Aggression","Forget_Prob","Morph_Range",
        "Dealer_Upcard","Player_Card1","Player_Card2","Win%","Lose%","Push%","Average_Return"
    ],
    "blackjack_results.csv": [
        "Split","Double","Insurance","Surrender","Aggression","Win","Lose","Push","Return"
    ],
    "card_counting_simulation_results.csv": [
        "Split","Double","Insurance","Surrender","Aggression","Win","Lose","Push","Return",
        "Win Rate","Lose Rate","Push Rate","Average Return"
    ],
    "strategy_simulation_results.csv": [
        "Split","Double","Insurance","Surrender","Aggression","Win","Lose","Push","Return"
    ],
    "top_10_strategy_return_rates.csv": [
        "Split","Double","Insurance","Surrender","Aggression",
        "Win Rate","Lose Rate","Push Rate","Average Return"
    ],
}

RENAME_RATE_MAP = {
    "Win%": "Win_Rate",
    "Lose%": "Lose_Rate",
    "Push%": "Push_Rate",
    "Win Rate": "Win_Rate",
    "Lose Rate": "Lose_Rate",
    "Push Rate": "Push_Rate",
}
RETURN_ALIASES = ("Average_Return", "Average Return", "Average Return ", "Return")

NUMERIC_CANDIDATES = [
    "Win_Rate","Lose_Rate","Push_Rate","Average_Return",
    "Split","Double","Insurance","Surrender","Aggression",
    "Forget_Prob","Morph_Range","Dealer_Upcard","Player_Card1","Player_Card2",
    "Win","Lose","Push"
]

def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names (rates/return) and coerce numerics.
    Rounds numeric columns to 2 decimals (safe for plotting).
    """
    log(f"Standardizing columns... Original: {df.columns.tolist()}")
    df = df.copy()
    df.rename(columns=RENAME_RATE_MAP, inplace=True)

    if "Average_Return" not in df.columns:
        for alias in RETURN_ALIASES[1:]:
            if alias in df.columns:
                df.rename(columns={alias: "Average_Return"}, inplace=True)
                break

    for col in NUMERIC_CANDIDATES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    numeric_cols = [c for c in NUMERIC_CANDIDATES if c in df.columns]
    if numeric_cols:
        df[numeric_cols] = df[numeric_cols].round(2)

    log(f"Standardized columns: {df.columns.tolist()} | shape={df.shape}")
    return df

def read_with_header(file_path: str, columns: List[str]) -> pd.DataFrame:
    """Read CSV without header row and assign provided columns."""
    start = time.time()
    df = pd.read_csv(file_path, header=None, names=columns, low_memory=False)
    log(f"Read {os.path.basename(file_path)}: shape={df.shape} in {time.time()-start:.2f}s")
    return standardize_columns(df)

#############################################
# Plotting Primitives
#############################################

def plot_return_vs_forget_prob(
    df: pd.DataFrame,
    strategy_filter: Dict[str, float],
    output_dir: str,
    base_name: str
) -> None:
    """Line: Average_Return vs Forget_Prob for a fixed strategy filter."""
    log(f"Plot: return vs forget prob for {base_name}")
    t0 = time.time()
    if "Forget_Prob" not in df.columns or "Average_Return" not in df.columns:
        log("Skip: required columns missing.")
        return

    condition = True
    for k, v in strategy_filter.items():
        if k in df.columns:
            condition &= (df[k] == v)

    subset = (
        df[condition]
        .groupby("Forget_Prob", as_index=False)["Average_Return"].mean()
        .sort_values("Forget_Prob")
    )
    if subset.empty:
        log(f"No data for filter {strategy_filter}")
        return

    plt.figure(figsize=(8, 5))
    sns.lineplot(data=subset, x="Forget_Prob", y="Average_Return", marker="o")
    plt.title("Average Return vs. Forget Probability")
    plt.xlabel("Forget Probability")
    plt.ylabel("Average Return")
    plt.grid(True)
    ensure_directory(output_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_return_vs_forget_prob.png"))
    plt.close()
    log(f"Done in {time.time()-t0:.2f}s")

def plot_heatmap_forget_morph(
    df: pd.DataFrame,
    strategy_filter: Dict[str, float],
    output_dir: str,
    base_name: str
) -> None:
    """Heatmap: Average_Return across Forget_Prob × Morph_Range for a fixed strategy filter."""
    log(f"Plot: heatmap forget×morph for {base_name}")
    t0 = time.time()
    needed = {"Forget_Prob", "Morph_Range", "Average_Return"}
    if not needed.issubset(df.columns):
        log("Skip: required columns missing.")
        return

    condition = True
    for k, v in strategy_filter.items():
        if k in df.columns:
            condition &= (df[k] == v)

    subset = (
        df[condition]
        .groupby(["Forget_Prob", "Morph_Range"], as_index=False)["Average_Return"]
        .mean()
    )
    if subset.empty:
        log(f"No data for filter {strategy_filter}")
        return

    pivot = subset.pivot(index="Forget_Prob", columns="Morph_Range", values="Average_Return")

    plt.figure(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Average Return by Forget_Prob × Morph_Range")
    plt.xlabel("Morph Range")
    plt.ylabel("Forget Probability")
    ensure_directory(output_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_heatmap_forget_morph.png"))
    plt.close()
    log(f"Done in {time.time()-t0:.2f}s")

def plot_strategy_comparison(df: pd.DataFrame, output_dir: str, base_name: str) -> None:
    """Bar: Average_Return by (Split, Double, Insurance, Surrender, Aggression[, Forget_Prob, Morph_Range])."""
    log(f"Plot: strategy comparison for {base_name}")
    t0 = time.time()
    req = ["Split","Double","Insurance","Surrender","Aggression","Average_Return"]
    if not all(c in df.columns for c in req):
        log("Skip: missing strategy columns.")
        return

    extra = [c for c in ["Forget_Prob","Morph_Range"] if c in df.columns]
    group_cols = req[:-1] + extra
    log(f"Grouping by: {group_cols}")
    g = df.groupby(group_cols, as_index=False)["Average_Return"].mean()
    if g.empty:
        log("No strategy rows.")
        return

    def make_label(row: pd.Series) -> str:
        label = (
            f"S:{row['Split']},D:{row['Double']},I:{row['Insurance']},"
            f"Su:{row['Surrender']},A:{row['Aggression']}"
        )
        if "Forget_Prob" in row.index:
            label += f",FP:{row['Forget_Prob']}"
        if "Morph_Range" in row.index:
            label += f",MR:{row['Morph_Range']}"
        return (label[:50] + "...") if len(label) > 50 else label

    g["Strategy"] = g.apply(make_label, axis=1)
    g = g.sort_values("Average_Return", ascending=False)

    plt.figure(figsize=(10, max(6, 0.4*len(g))))
    sns.barplot(data=g, x="Average_Return", y="Strategy", color="blue")
    plt.title("Strategy Comparison by Average Return")
    plt.xlabel("Average Return")
    plt.ylabel("Strategy")
    ensure_directory(output_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_strategy_comparison.png"), bbox_inches="tight")
    plt.close()
    log(f"Done in {time.time()-t0:.2f}s")

def plot_top_10_return_rates(df: pd.DataFrame, output_dir: str) -> None:
    """Bar: Top-10 strategies by Average_Return."""
    log("Plot: top-10 return rates")
    if df.empty:
        log("No data for top_10_return_rates.csv")
        return

    req = ["Split","Double","Insurance","Surrender","Aggression","Average_Return"]
    df = df.dropna(subset=req).copy()
    if df.empty:
        log("No valid rows for top-10 plot.")
        return

    df["Strategy"] = df.apply(
        lambda r: f"S:{r['Split']:.1f}, D:{r['Double']:.1f}, I:{r['Insurance']:.1f}, R:{r['Surrender']:.1f}, A:{r['Aggression']:.1f}",
        axis=1
    )
    df = df.sort_values("Average_Return", ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x="Average_Return", y="Strategy", color="blue")
    plt.title("Top 10 Return Rates by Strategy")
    plt.xlabel("Average Return")
    plt.ylabel("Strategy")
    ensure_directory(output_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "top_10_return_rates_strategy.png"), bbox_inches="tight")
    plt.close()
    log("Done.")

def plot_strategies_baseline_heatmaps(df: pd.DataFrame, output_dir: str) -> None:
    """
    Panel of heatmaps: For up to 12 distinct strategy rows, plot Dealer_Upcard × Player_Hand
    colored by Average_Return.
    """
    log("Plot: baseline strategy heatmaps (panel)")
    req = [
        "Split","Double","Insurance","Surrender","Aggression",
        "Forget_Prob","Morph_Range","Dealer_Upcard","Player_Card1","Player_Card2","Average_Return"
    ]
    df = df.dropna(subset=req).copy()
    if df.empty:
        log("No valid baseline rows for heatmaps.")
        return

    # Player hand label
    df["Player_Hand"] = df.apply(
        lambda x: f"{int(x['Player_Card1'])}-{int(x['Player_Card2'])}", axis=1
    )

    strat_cols = ["Split","Double","Insurance","Surrender","Aggression","Forget_Prob","Morph_Range"]
    strategies = df[strat_cols].drop_duplicates().reset_index(drop=True)

    rows, cols = 3, 4
    total = rows * cols
    strategies = strategies.iloc[:min(total, len(strategies))]

    fig, axes = plt.subplots(rows, cols, figsize=(20, 12))
    axes = axes.flatten()

    for idx, ax in enumerate(axes):
        if idx >= len(strategies):
            ax.set_visible(False)
            continue

        strat = strategies.iloc[idx]
        cond = np.ones(len(df), dtype=bool)
        for c in strat_cols:
            cond &= (df[c] == strat[c])
        subset = df[cond]

        pivot = subset.pivot(index="Dealer_Upcard", columns="Player_Hand", values="Average_Return")
        if pivot.empty:
            ax.set_visible(False)
            continue

        sns.heatmap(pivot, annot=False, cmap="YlGnBu", ax=ax, cbar_kws={"label": "Avg Return"})
        title = (f"S:{strat['Split']:.1f},D:{strat['Double']:.1f},I:{strat['Insurance']:.1f},"
                 f"R:{strat['Surrender']:.1f},A:{strat['Aggression']:.1f},"
                 f"F:{strat['Forget_Prob']:.1f},M:{strat['Morph_Range']:.1f}")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Player Hand")
        ax.set_ylabel("Dealer Upcard")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    plt.tight_layout()
    ensure_directory(output_dir)
    plt.savefig(os.path.join(output_dir, "baseline_strategy_heatmaps.png"), bbox_inches="tight")
    plt.close()
    log("Done.")

def plot_card_counting_comparison(top10_df: pd.DataFrame, base_df: pd.DataFrame, output_dir: str) -> None:
    """Bar: mean Average_Return of unique top-10 strategies vs the mean baseline return."""
    log("Plot: top strategies vs base comparison")
    req = ["Split","Double","Insurance","Surrender","Aggression","Average_Return"]
    t10 = top10_df.dropna(subset=req).copy()
    base = base_df.dropna(subset=["Average_Return"]).copy()
    if t10.empty or base.empty:
        log("Skip: missing data for comparison.")
        return

    strat_cols = ["Split","Double","Insurance","Surrender","Aggression"]
    grouped = (
        t10.groupby(strat_cols, as_index=False)["Average_Return"].mean()
        .sort_values("Average_Return", ascending=False)
    )
    grouped["Strategy"] = grouped.apply(
        lambda r: f"S:{r['Split']:.1f}, D:{r['Double']:.1f}, I:{r['Insurance']:.1f}, R:{r['Surrender']:.1f}, A:{r['Aggression']:.1f}",
        axis=1
    )

    base_avg = base["Average_Return"].mean()
    final_df = pd.concat(
        [grouped[["Strategy","Average_Return"]],
         pd.DataFrame([{"Strategy": "Base Strategy", "Average_Return": base_avg}])],
        ignore_index=True
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(data=final_df, x="Average_Return", y="Strategy", color="blue")
    plt.title("Top Strategies vs Base Strategy (Average Return)")
    plt.xlabel("Average Return")
    plt.ylabel("Strategy")
    ensure_directory(output_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "card_counting_comparison.png"), bbox_inches="tight")
    plt.close()
    log("Done.")

def plot_forget_morph_scatter_matrix(top_df: pd.DataFrame, base_df: pd.DataFrame, output_dir: str) -> None:
    """Scatter-matrix of forget/morph and rates (top strategies only)."""
    log("Plot: forget/morph scatter-matrix")
    req = ["Forget_Prob","Morph_Range","Win_Rate","Lose_Rate","Push_Rate","Average_Return"]
    t10 = top_df.dropna(subset=req).copy()
    if t10.empty:
        log("No valid rows for scatter matrix.")
        return

    feats = ["Forget_Prob","Morph_Range","Win_Rate","Lose_Rate","Push_Rate","Average_Return"]
    plt.figure(figsize=(12, 8))
    axs = scatter_matrix(t10[feats], figsize=(12, 8), diagonal="hist", alpha=0.5, color="blue")
    plt.suptitle("Scatter Matrix: Top Morphing Card Counting Strategies", fontsize=14)

    # Format ticks on all subplots
    for row in axs:
        for ax in row:
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    # Optional: scale first row y-lims (Forget_Prob on y)
    for ax in axs[0, :]:
        ax.set_ylim(0, 0.25)
        ax.set_yticks(np.arange(0, 0.26, 0.05))
        ax.set_yticklabels([f"{v:.2f}" for v in np.arange(0, 0.26, 0.05)])

    ensure_directory(output_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "top_10_forget_morph_scatter_matrix.png"), bbox_inches="tight")
    plt.close()
    log("Done.")

def plot_card_value_scatter(top_df: pd.DataFrame, base_df: pd.DataFrame, output_dir: str) -> None:
    """Scatter panels: pairings between cards/rates/return for top vs base."""
    log("Plot: card value scatter panels")
    pairs: List[Tuple[str, str]] = [
        ("Dealer_Upcard", "Player_Card1"),
        ("Dealer_Upcard", "Player_Card2"),
        ("Dealer_Upcard", "Win_Rate"),
        ("Dealer_Upcard", "Lose_Rate"),
        ("Dealer_Upcard", "Push_Rate"),
        ("Dealer_Upcard", "Average_Return"),
        ("Player_Card1", "Player_Card2"),
        ("Player_Card1", "Win_Rate"),
        ("Player_Card1", "Lose_Rate"),
        ("Player_Card1", "Push_Rate"),
        ("Player_Card1", "Average_Return"),
        ("Player_Card2", "Win_Rate"),
    ]

    combined = pd.concat([top_df, base_df], ignore_index=True).dropna(how="any")
    if combined.empty:
        log("No data for card value scatter.")
        return

    # Keep only valid pairs present in the data
    valid_pairs = []
    for x, y in pairs:
        if x in combined.columns and y in combined.columns:
            sub = combined[[x, y]].dropna()
            if not sub.empty:
                valid_pairs.append((x, y))
    if not valid_pairs:
        log("No valid feature pairs.")
        return

    k = len(valid_pairs)
    rows = min(3, ceil(k / 4))
    cols = 4 if k > 4 else k

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    # Split back into top/base by original lengths
    top_len = len(top_df)
    top_data = combined.iloc[:top_len]
    base_data = combined.iloc[top_len:]

    for i, (x, y) in enumerate(valid_pairs):
        ax = axes[i]
        t10 = top_data[[x, y]].dropna()
        base = base_data[[x, y]].dropna()

        if not t10.empty:
            ax.scatter(t10[x], t10[y], alpha=0.7, edgecolor="black", label="Top10")
        if not base.empty:
            ax.scatter(base[x], base[y], marker="*", s=150, alpha=0.9, edgecolor="black", label="Base")

        ax.set_xlabel(x)
        ax.set_ylabel(y)
        if i == 0:
            ax.legend()

    # Remove unused axes
    for j in range(k, rows * cols):
        fig.delaxes(axes[j])

    ensure_directory(output_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "card_value_scatter.png"), bbox_inches="tight")
    plt.close()
    log("Done.")

#############################################
# Orchestration
#############################################

def process_single_known_file(file_path: str, output_dir: str) -> None:
    """
    One-off convenience for the 'earlier' CSVs:
    - If forget/morph present: line + heatmap
    - Else: strategy comparison
    """
    fname = os.path.basename(file_path)
    if fname not in FILE_COLUMNS:
        log(f"Unknown file type: {fname}. Skipping.")
        return

    log(f"Processing file: {fname}")
    df = read_with_header(file_path, FILE_COLUMNS[fname])

    # Example fixed strategy filter (can be tuned)
    example_strategy = {
        "Split": 1.1, "Double": 0.0, "Insurance": 1.4, "Surrender": 1.0, "Aggression": 0.0
    }

    base_name = os.path.splitext(fname)[0]
    if {"Forget_Prob","Morph_Range"}.issubset(df.columns):
        plot_return_vs_forget_prob(df, example_strategy, output_dir, base_name)
        plot_heatmap_forget_morph(df, example_strategy, output_dir, base_name)
    else:
        plot_strategy_comparison(df, output_dir, base_name)

    log(f"Finished {fname}")

def run_full_dashboard(directory: str, output_dir: str) -> None:
    """
    The "all-in" path that mirrors your second script:
    - Loads the five primary CSVs (top_10 + baseline + forget/morph)
    - Produces all summary figures
    """
    # Resolve paths
    req_files = [
        "top_10_return_rates.csv",
        "top_10_strategies_baseline.csv",
        "base_strategy_baseline.csv",
        "top_10_strategies_forget_morph.csv",
        "base_strategy_forget_morph.csv",
    ]
    paths = {name: find_file(name, directory) for name in req_files}
    if any(p is None for p in paths.values()):
        missing = [k for k, v in paths.items() if v is None]
        log(f"One or more required files are missing: {missing}")
        return

    # Load + standardize
    dfs = {
        k: read_with_header(paths[k], FILE_COLUMNS[k])
        for k in req_files
    }

    # Produce plots
    plot_top_10_return_rates(dfs["top_10_return_rates.csv"], output_dir)

    combined_baseline = pd.concat(
        [dfs["top_10_strategies_baseline.csv"], dfs["base_strategy_baseline.csv"]],
        ignore_index=True
    )
    plot_strategies_baseline_heatmaps(combined_baseline, output_dir)
    plot_card_counting_comparison(
        dfs["top_10_strategies_baseline.csv"], dfs["base_strategy_baseline.csv"], output_dir
    )
    plot_forget_morph_scatter_matrix(
        dfs["top_10_strategies_forget_morph.csv"], dfs["base_strategy_forget_morph.csv"], output_dir
    )
    plot_card_value_scatter(
        dfs["top_10_strategies_baseline.csv"], dfs["base_strategy_baseline.csv"], output_dir
    )

#############################################
# Main
#############################################

def main(directory: str = ".", output_dir: str = "graphs") -> None:
    """
    Default behavior:
      1) Try to run the full dashboard (expects 5 key CSVs).
      2) Also attempt per-file fallbacks for any other known CSVs found.
    """
    ensure_directory(output_dir)
    log(f"Files in {directory}: {os.listdir(directory)}")

    # 1) Full set (produces the big collection of figures)
    run_full_dashboard(directory, output_dir)

    # 2) Per-file fallbacks for other known names if present
    #    (skips ones already used by dashboard)
    for name in FILE_COLUMNS:
        path = find_file(name, directory)
        if path:
            # Avoid re-processing the 5 “dashboard” files here; their plots are already handled
            if name in {
                "top_10_return_rates.csv",
                "top_10_strategies_baseline.csv",
                "base_strategy_baseline.csv",
                "top_10_strategies_forget_morph.csv",
                "base_strategy_forget_morph.csv",
            }:
                continue
            process_single_known_file(path, output_dir)

if __name__ == "__main__":
    main(directory=".", output_dir="graphs")

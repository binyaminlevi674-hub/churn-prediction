"""Exploratory data analysis: a few plots that explain who churns and why.

Run:  python eda.py
Saves figures to results/.
"""
import os

import matplotlib.pyplot as plt

from churn import load_clean, TARGET


def main(out_dir: str = "results"):
    os.makedirs(out_dir, exist_ok=True)
    df = load_clean()

    overall = df[TARGET].mean()
    print(f"Rows: {len(df):,} | overall churn rate: {overall:.1%}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1) Churn rate by contract type — usually the strongest single driver.
    by_contract = df.groupby("Contract")[TARGET].mean().sort_values()
    axes[0].bar(by_contract.index, by_contract.values, color="#c0504d")
    axes[0].axhline(overall, color="grey", linestyle="--", linewidth=1)
    axes[0].set_title("Churn rate by contract")
    axes[0].set_ylabel("Churn rate")
    axes[0].tick_params(axis="x", rotation=20)

    # 2) Tenure distribution, churned vs retained.
    axes[1].hist([df.loc[df[TARGET] == 0, "tenure"], df.loc[df[TARGET] == 1, "tenure"]],
                 bins=20, stacked=True, label=["retained", "churned"],
                 color=["#4f81bd", "#c0504d"])
    axes[1].set_title("Tenure distribution")
    axes[1].set_xlabel("Tenure (months)")
    axes[1].legend()

    # 3) Monthly charges, churned vs retained.
    axes[2].hist([df.loc[df[TARGET] == 0, "MonthlyCharges"], df.loc[df[TARGET] == 1, "MonthlyCharges"]],
                 bins=20, stacked=True, label=["retained", "churned"],
                 color=["#4f81bd", "#c0504d"])
    axes[2].set_title("Monthly charges")
    axes[2].set_xlabel("Monthly charges ($)")
    axes[2].legend()

    plt.tight_layout()
    path = os.path.join(out_dir, "eda.png")
    plt.savefig(path, dpi=120)
    print(f"Saved {path}")

    print("\nChurn rate by contract type:")
    print((by_contract * 100).round(1).astype(str) + "%")


if __name__ == "__main__":
    main()

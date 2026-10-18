"""Plot convergence curves from the scaled federated experiment output."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parents[1]
    results_path = root / "results" / "federated_ton_iot_results.json"
    with results_path.open() as handle:
        results = json.load(handle)["results"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, history in results.items():
        rounds = [item["round"] for item in history]
        label = "FedAvg + DP" if name == "fedavg_dp" else name.title()
        axes[0].plot(rounds, [item["macro_f1"] for item in history], marker="o", label=label)
        axes[1].plot(rounds, [item["weighted_f1"] for item in history], marker="o", label=label)

    axes[0].set_title("Federated macro F1 convergence")
    axes[1].set_title("Federated weighted F1 convergence")
    for axis in axes:
        axis.set_xlabel("Round")
        axis.set_ylabel("F1")
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.3)
        axis.legend()
    fig.tight_layout()
    output = root / "results" / "federated_convergence.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
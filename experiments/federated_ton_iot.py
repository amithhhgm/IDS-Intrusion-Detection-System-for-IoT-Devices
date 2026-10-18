"""Scaled Flower FedAvg/FedProx simulation with an Opacus DP-SGD variant."""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import flwr as fl
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RESULT_DIR  # noqa: E402
from data.loader import load_ton_iot  # noqa: E402
from data.preprocessing import dirichlet_split, fit_scaler, prepare_test_data, scale, split_dataset  # noqa: E402
from data.schema import FEATURE_NAMES  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("federated_ton_iot")


class TabularNet(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(78, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def arrays_from_model(model):
    return [value.detach().cpu().numpy().copy() for value in model.state_dict().values()]


def load_arrays(model, arrays):
    state = model.state_dict()
    model.load_state_dict({key: torch.tensor(value) for key, value in zip(state, arrays)})


def aggregate_fit_metrics(metrics):
    """Weighted Flower fit-metric aggregation for future client metrics."""
    total_examples = sum(num_examples for num_examples, _ in metrics)
    if not total_examples:
        return {}
    keys = set().union(*(client_metrics for _, client_metrics in metrics))
    return {
        key: sum(num_examples * client_metrics[key] for num_examples, client_metrics in metrics)
        / total_examples
        for key in keys
        if all(key in client_metrics for _, client_metrics in metrics)
    }


def _accountant_mechanism():
    from opacus import PrivacyEngine

    return PrivacyEngine().accountant.mechanism()


def local_train(
    global_arrays, X, y, strategy, dp=False, epochs=1, batch_size=1024,
    proximal_mu=0.01, cumulative_accountant=None, learning_rate=0.05,
    dp_max_grad_norm=1.0, dp_target_epsilon=5.0, dp_target_delta=1e-5,
    dp_secure_mode=True,
):
    model = TabularNet()
    load_arrays(model, global_arrays)
    reference = [parameter.detach().clone() for parameter in model.parameters()]
    dataset = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    privacy_engine = None
    if dp:
        from opacus import PrivacyEngine
        privacy_engine = PrivacyEngine(secure_mode=dp_secure_mode)
        model, optimizer, loader = privacy_engine.make_private_with_epsilon(
            module=model, optimizer=optimizer, data_loader=loader,
            epochs=epochs, target_epsilon=dp_target_epsilon, target_delta=dp_target_delta,
            max_grad_norm=dp_max_grad_norm,
        )
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for features, labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(features), labels)
            if strategy == "fedprox":
                proximal_penalty = sum(
                    torch.sum((parameter - old) ** 2)
                    for parameter, old in zip(model.parameters(), reference)
                )
                loss = loss + 0.5 * proximal_mu * proximal_penalty
            loss.backward()
            optimizer.step()
    if privacy_engine is not None and cumulative_accountant is not None:
        for noise_multiplier, sample_rate, steps in privacy_engine.accountant.history:
            for _ in range(steps):
                cumulative_accountant.step(
                    noise_multiplier=noise_multiplier,
                    sample_rate=sample_rate,
                )
    return arrays_from_model(model), len(dataset)


def run(
    strategy, client_data, X_test, y_test, rounds=12, dp=False, batch_size=1024,
    proximal_mu=0.01, learning_rate=0.05, dp_max_grad_norm=1.0,
    dp_target_epsilon=5.0, dp_target_delta=1e-5, dp_secure_mode=True,
):
    global_model = TabularNet()
    global_arrays = arrays_from_model(global_model)
    flower_strategy = fl.server.strategy.FedAvg(
        fit_metrics_aggregation_fn=aggregate_fit_metrics,
    )
    cumulative_accountants = None
    accounting_delta = 1 / sum(len(y_client) for _, y_client in client_data)
    if dp:
        from opacus.accountants import create_accountant

        cumulative_accountants = [
            create_accountant("rdp") for _ in client_data
        ]
    history = []
    for round_number in range(1, rounds + 1):
        round_started = time.perf_counter()
        results = []
        for client_id, (X_client, y_client) in enumerate(client_data):
            arrays, count = local_train(
                global_arrays, X_client, y_client, strategy, dp=dp,
                batch_size=batch_size, proximal_mu=proximal_mu,
                learning_rate=learning_rate, dp_max_grad_norm=dp_max_grad_norm,
                dp_target_epsilon=dp_target_epsilon,
                dp_target_delta=dp_target_delta, dp_secure_mode=dp_secure_mode,
                cumulative_accountant=(
                    cumulative_accountants[client_id]
                    if cumulative_accountants else None
                ),
            )
            fit = fl.common.FitRes(
                status=fl.common.Status(code=fl.common.Code.OK, message="ok"),
                parameters=fl.common.ndarrays_to_parameters(arrays),
                num_examples=count,
                metrics={},
            )
            results.append((None, fit))
        aggregated, _ = flower_strategy.aggregate_fit(round_number, results, [])
        global_arrays = fl.common.parameters_to_ndarrays(aggregated)
        load_arrays(global_model, global_arrays)
        with torch.no_grad():
            predictions = global_model(torch.tensor(X_test, dtype=torch.float32)).argmax(1).numpy()
        history.append({
            "round": round_number,
            "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
            "epsilon": (
                max(
                    accountant.get_epsilon(accounting_delta)
                    for accountant in cumulative_accountants
                )
                if cumulative_accountants else None
            ),
            "epsilon_by_client": (
                [
                    accountant.get_epsilon(accounting_delta)
                    for accountant in cumulative_accountants
                ]
                if cumulative_accountants else None
            ),
            "epsilon_delta": accounting_delta if cumulative_accountants else None,
            "wall_clock_seconds": round(time.perf_counter() - round_started, 3),
        })
        logger.info(
            "%s round %d/%d: macro_f1=%.4f weighted_f1=%.4f time=%.1fs",
            strategy + ("+DP" if dp else ""), round_number, rounds,
            history[-1]["macro_f1"], history[-1]["weighted_f1"],
            history[-1]["wall_clock_seconds"],
        )
    return history


def main():
    parser = argparse.ArgumentParser(description="Scaled federated ToN-IoT experiment")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--max-client-rows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fedprox-mu", type=float, default=0.001)
    parser.add_argument("--mu-sweep", action="store_true")
    parser.add_argument("--skip-dp", action="store_true")
    parser.add_argument("--only-dp", action="store_true")
    parser.add_argument("--dp-batch-size", type=int, default=None)
    parser.add_argument("--dp-learning-rate", type=float, default=0.05)
    parser.add_argument("--dp-max-grad-norm", type=float, default=5.0)
    parser.add_argument("--dp-target-epsilon", type=float, default=5.0)
    parser.add_argument("--dp-target-delta", type=float, default=1e-5)
    parser.add_argument("--disable-dp-secure-mode", action="store_true")
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.5)
    parser.add_argument(
        "--dirichlet-alpha-sweep", type=float, nargs="+", metavar="ALPHA",
        help="Run and append results for each supplied Dirichlet alpha.",
    )
    args = parser.parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    frame = load_ton_iot(target_column="type", network_only=True)
    train_df, _, test_df = split_dataset(frame)
    scaler = fit_scaler(train_df[FEATURE_NAMES].values)
    X_train = scale(train_df[FEATURE_NAMES].values, scaler)
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    X_test, y_test = prepare_test_data(test_df, scaler)
    alpha_values = args.dirichlet_alpha_sweep or [args.dirichlet_alpha]
    alpha_results = {}
    for alpha in alpha_values:
        clients = dirichlet_split(
            X_train, y_train, n_clients=3, alpha=alpha, seed=args.seed,
        )
        if args.max_client_rows is not None:
            clients = [
                (X_client[:args.max_client_rows], y_client[:args.max_client_rows])
                for X_client, y_client in clients
            ]

        results = {}
        if args.only_dp:
            results["fedavg_dp"] = run(
                "fedavg", clients, X_test, y_test, rounds=args.rounds,
                dp=True, batch_size=args.dp_batch_size or args.batch_size,
                proximal_mu=args.fedprox_mu,
                learning_rate=args.dp_learning_rate,
                dp_max_grad_norm=args.dp_max_grad_norm,
                dp_target_epsilon=args.dp_target_epsilon,
                dp_target_delta=args.dp_target_delta,
                dp_secure_mode=not args.disable_dp_secure_mode,
            )
        elif args.mu_sweep:
            results["fedavg"] = run(
                "fedavg", clients, X_test, y_test, rounds=args.rounds,
                dp=False, batch_size=args.batch_size,
            )
            for mu in [0.001, 0.01, 0.1, 1.0]:
                np.random.seed(args.seed)
                torch.manual_seed(args.seed)
                results[f"fedprox_mu_{mu:g}"] = run(
                    "fedprox", clients, X_test, y_test, rounds=args.rounds,
                    dp=False, batch_size=args.batch_size, proximal_mu=mu,
                )
        else:
            strategies = [("fedavg", False), ("fedprox", False)]
            if not args.skip_dp:
                strategies.append(("fedavg", True))
            for strategy, dp in strategies:
                name = "fedavg_dp" if dp else strategy
                results[name] = run(
                    strategy, clients, X_test, y_test, rounds=args.rounds,
                    dp=dp,
                    batch_size=(args.dp_batch_size or args.batch_size) if dp else args.batch_size,
                    proximal_mu=args.fedprox_mu,
                    learning_rate=args.dp_learning_rate if dp else 0.05,
                    dp_max_grad_norm=args.dp_max_grad_norm,
                    dp_target_epsilon=args.dp_target_epsilon,
                    dp_target_delta=args.dp_target_delta,
                    dp_secure_mode=not args.disable_dp_secure_mode,
                )
        result_key = f"alpha_{alpha:g}_seed_{args.seed}"
        if args.run_tag:
            result_key += f"_{args.run_tag}"
        alpha_results[result_key] = {
            "alpha": alpha,
            "seed": args.seed,
            "dp_batch_size": args.dp_batch_size or args.batch_size,
            "dp_learning_rate": args.dp_learning_rate,
            "dp_max_grad_norm": args.dp_max_grad_norm,
            "dp_target_epsilon": args.dp_target_epsilon,
            "dp_target_delta": args.dp_target_delta,
            "dp_secure_mode": not args.disable_dp_secure_mode,
            "clients": [len(y_client) for _, y_client in clients],
            "results": results,
        }

    output = RESULT_DIR / "federated_ton_iot_results.json"
    existing = json.loads(output.read_text()) if output.exists() else {}
    existing.setdefault("dirichlet_results", {}).update(alpha_results)
    existing.update({
        "dataset_rows": len(frame),
        "rounds": args.rounds,
        "batch_size": args.batch_size,
        "architecture": "78 -> 128 -> 64 -> 10 MLP",
        "random_seed": args.seed,
        "fedprox_mu": args.fedprox_mu,
        "proximal_loss": "loss + 0.5 * mu * sum((local_parameter - global_parameter)^2)",
        "dp_target_epsilon_per_client_round": args.dp_target_epsilon,
        "dp_target_delta": args.dp_target_delta,
        "dp_accountant": _accountant_mechanism() if any(
            name.endswith("_dp") for name in results
        ) else None,
        "dp_cumulative_accountant": "rdp" if any(
            name.endswith("_dp") for name in results
        ) else None,
        "dp_accounting_note": (
            "Epsilon is cumulatively composed across every local DP step in all "
            "federated rounds; delta is 1 / total training samples."
        ),
    })
    output.write_text(json.dumps(existing, indent=2))
    logger.info("Saved %s", output)


if __name__ == "__main__":
    main()
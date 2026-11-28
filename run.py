import argparse
import json
from pathlib import Path
from method.experiment import _bounds_to_parameters, _fit_evaluate, _make_search_objective, _prepare_data
from method.metrics import regression_metrics
from method.optimizers import whale_optimize_hybrid


def main():
    parser = argparse.ArgumentParser(description="One-hour-ahead IWOA-MH-LSSVM forecast.")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    cfg = json.loads(Path(__file__).with_name("config.json").read_text())
    if args.data:
        cfg["dataset"]["path"] = str(args.data)
    prepared = _prepare_data(cfg)
    objective = _make_search_objective(prepared, cfg, args.seed)
    result = whale_optimize_hybrid(objective, [0, 0], [1, 1], seed=args.seed, **cfg["optimization"])
    gamma, sigma = _bounds_to_parameters(result.best_position, cfg["lssvm"]["gamma_bounds"], cfg["lssvm"]["sigma_bounds"])
    pred, _, actual, _ = _fit_evaluate(prepared, cfg, gamma, sigma)
    print(json.dumps(dict(seed=args.seed, gamma=gamma, sigma=sigma, test=regression_metrics(actual, pred)), indent=2))


if __name__ == "__main__":
    main()

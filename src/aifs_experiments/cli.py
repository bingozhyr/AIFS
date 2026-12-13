"""Single-configuration training, data preparation and result plotting."""
import argparse
from pathlib import Path
import json
from . import GLM_METHODS


def main(argv=None):
    p = argparse.ArgumentParser(prog="aifs", description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    g = commands.add_parser("glm", help="Train one generalized-linear model on one fold")
    g.add_argument("--data", required=True)
    g.add_argument("--output", required=True)
    g.add_argument("--task", choices=["cbmc", "pbmc", "pancreas", "liver", "retina"], required=True)
    g.add_argument("--fold", type=int, required=True)
    g.add_argument("--method", choices=GLM_METHODS, default="aifs_l0")
    g.add_argument("--backend", choices=["sa", "cim"], default="sa")
    g.add_argument("--curvature", choices=["full", "diagonal", "first_order"], default="full")
    for name, default, type_ in [("penalty", .001, float), ("target-k", 10, int),
        ("alpha", 1e-5, float), ("threads", 1, int), ("base-seed", 0, int),
        ("learning-rate", .01, float), ("precision-size", 1001, int)]:
        g.add_argument("--"+name, type=type_, default=default)
    g.add_argument("--seed", type=int)
    g.add_argument("--cardinality-strength", type=float,
                   help="Fixed quadratic penalty strength, required for aifs_card")
    g.add_argument("--max-iter", type=int)
    g.add_argument("--gate-max-epochs", type=int)
    g.add_argument("--resume", action="store_true")
    g.add_argument("--record-performance", action="store_true",
                   help="Record AIFS internal-test metrics after each iteration for diagnostic plots")
    g.add_argument("--allow-cloud", action="store_true")
    n = commands.add_parser("neural", help="Train one neural reconstruction model on one fold")
    n.add_argument("--data", required=True)
    n.add_argument("--output", required=True)
    n.add_argument("--config", required=True)
    n.add_argument("--initialization")
    n.add_argument("--method", choices=["aifs", "fae", "stg", "reconst", "lassonet", "hvg"])
    n.add_argument("--fold", type=int)
    n.add_argument("--device")
    n.add_argument("--backend", choices=["sa", "split_sa"])
    for name in ["prepare-glm", "prepare-neural"]:
        d = commands.add_parser(name, help="Prepare data for " + (
            "generalized-linear prediction" if name == "prepare-glm" else "neural reconstruction"))
        d.add_argument("--data", required=True)
        d.add_argument("--output", required=True)
        if name == "prepare-glm":
            d.add_argument("--task", choices=["regression", "classification"], required=True)
            d.add_argument("--hvg", type=int, default=1000)
    z = commands.add_parser("plot", help="Plot completed generalized-linear experiments")
    z.add_argument("--results", required=True)
    z.add_argument("--output", required=True)
    z.add_argument("--external")
    z.add_argument("--comparison", choices=["benchmark", "curvature"], default="benchmark")
    args = vars(p.parse_args(argv))
    command = args.pop("command")
    if command == "glm":
        allowed = args.pop("allow_cloud")
        if args.get("backend") == "cim" and not allowed:
            p.error("CIM submission requires --allow-cloud and valid service authorization")
        if args["method"] == "aifs_card" and args["cardinality_strength"] is None:
            p.error("aifs_card requires --cardinality-strength for one fixed-strength fit")
        if args["method"] != "aifs_card" and args["cardinality_strength"] is not None:
            p.error("--cardinality-strength applies only to aifs_card")
        from .glm import run
        print(json.dumps(run(**args), indent=2))
    elif command == "neural":
        from .neural.training import Config, run
        values = json.loads(Path(args.pop("config")).read_text())
        data, output, init = args.pop("data"), args.pop("output"), args.pop("initialization")
        values.update({k:v for k,v in args.items() if v is not None})
        print(json.dumps(run(data, output, Config(**values), initialization=init), indent=2))
    elif command == "prepare-glm":
        from .data import prepare_glm
        prepare_glm(args.pop("data"), args.pop("output"), **args)
    elif command == "prepare-neural":
        from .data import prepare_neural
        prepare_neural(args["data"], args["output"])
    elif command == "plot":
        from .plotting import plot_results
        plot_results(args["results"], args["output"], external=args["external"], comparison=args["comparison"])


if __name__ == "__main__":
    main()

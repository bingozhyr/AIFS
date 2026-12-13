"""Summarize completed single-run outputs without launching or selecting models."""
import argparse
import csv
import json
from pathlib import Path
import statistics

FAMILIES = ("neural_benchmark","neural_curvature","neural_ema","neural_cap")


def label(config, family):
    if family == "neural_ema":
        return f"beta={config['ema']:g}"
    if family == "neural_cap":
        return "No cap" if config["support_cap"] is None else f"cap={config['support_cap']}"
    if family == "neural_curvature":
        return {"full":"Full","diagonal":"Diagonal","first_order":"First order"}[config["curvature"]]
    if config["method"] == "aifs":
        return "AIFS (14-bit)" if config["backend"] == "split_sa" else "AIFS (full precision)"
    return dict(fae="FAE",stg="STG",reconst="ReconST",lassonet="LassoNet",hvg="HVG")[config["method"]]


def summarize(results, comparison="benchmark"):
    family = "neural_" + comparison
    if family not in FAMILIES:
        raise ValueError(f"Unknown comparison: {comparison}")
    root = Path(results)
    folders = sorted({p.parent for name in ("request.json", "result.json") for p in root.rglob(name)})
    if not folders:
        raise ValueError("No neural run outputs found")
    groups = {}
    configurations = {}
    for out in folders:
        if not all((out/name).is_file() for name in ("request.json", "result.json")):
            raise ValueError(f"Incomplete neural run: {out}")
        request = json.loads((out/"request.json").read_text())
        if "config" not in request:
            raise ValueError(f"Expected neural run configuration: {out}")
        cfg = request["config"]
        if comparison != "benchmark" and (cfg["method"] != "aifs" or cfg["backend"] != "sa"):
            raise ValueError("Curvature and sensitivity reports require full-precision AIFS runs")
        if comparison != "curvature" and cfg["curvature"] != "full":
            raise ValueError("Use the curvature comparison for curvature ablation runs")
        if comparison == "ema" and cfg["support_cap"] != 3:
            raise ValueError("EMA comparison requires a fixed support cap of 3")
        if comparison == "cap" and (cfg["ema"] != .95 or cfg["support_cap"] not in (3, None)):
            raise ValueError("Cap comparison requires EMA 0.95 and cap 3 or no cap")
        row = json.loads((out/"result.json").read_text())
        if row["fold"] != cfg["fold"] or row["method"] != cfg["method"]:
            raise ValueError("Result method/fold mismatch")
        key = (family, label(cfg,family))
        shared = {k:v for k,v in cfg.items() if k != "fold"}
        if configurations.setdefault(key, shared) != shared:
            raise ValueError("Each reported group must use one configuration across folds")
        groups.setdefault(key,[]).append((out,row))
    if comparison != "benchmark":
        varied = {"curvature": "curvature", "ema": "ema", "cap": "support_cap"}[comparison]
        shared = [{k:v for k,v in cfg.items() if k != varied} for cfg in configurations.values()]
        if any(cfg != shared[0] for cfg in shared[1:]):
            raise ValueError("Ablation groups must differ only in the compared parameter")
    summary,trajectories = [],[]
    for (family,name),group in groups.items():
        if sorted(r["fold"] for _,r in group) != list(range(5)):
            raise ValueError("Each reported configuration requires five distinct folds")
        row = dict(family=family,method=name)
        fields = ("validation_r2",) if family in {"neural_ema","neural_cap"} else ("external_r2","external_mse")
        for field in ("k",*fields):
            values = [r["selected"]["k"] if field=="k" else
                      r[field.split("_")[0]][field.split("_")[1]] for _,r in group]
            row[field] = statistics.mean(values)
            row[field+"_sd"] = statistics.stdev(values)
        summary.append(row)
        if family == "neural_cap":
            by_round = {}
            for folder,_ in group:
                initial = folder/"initial_metrics.json"
                if initial.exists():
                    by_round.setdefault(0,[]).append(json.loads(initial.read_text()))
                for step in json.loads((folder/"history.json").read_text()):
                    if step["phase"] == "alternating":
                        by_round.setdefault(step["index"],[]).append(step)
            for index,steps in sorted(by_round.items()):
                if len(steps) != 5:
                    raise ValueError("Incomplete cap trajectory")
                item = dict(method=name,round=index,k=statistics.mean(s["k"] for s in steps))
                if all("validation" in s for s in steps):
                    item["validation_r2"] = statistics.mean(s["validation"]["r2"] for s in steps)
                trajectories.append(item)
    return summary,trajectories


def report(results, output, comparison="benchmark"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows,trajectories = summarize(results, comparison)
    out = Path(output)
    out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(rows,indent=2)+"\n")
    (out/"cap_trajectories.json").write_text(json.dumps(trajectories,indent=2)+"\n")
    if trajectories:
        fig,axes = plt.subplots(2,1,figsize=(5,6),layout="constrained")
        for name in sorted({r["method"] for r in trajectories}):
            group = sorted((r for r in trajectories if r["method"]==name),key=lambda r:r["round"])
            for ax,field,title in zip(axes,("k","validation_r2"),("Selected genes","Validation R2")):
                available = [r for r in group if field in r]
                ax.plot([r["round"] for r in available],[r[field] for r in available],label=name)
                ax.set(xlabel="Alternating round",ylabel=title)
                ax.spines[["top","right"]].set_visible(False)
                ax.legend(frameon=False)
        for ext in ("pdf","png"):
            fig.savefig(out/f"cap_trajectories.{ext}",dpi=220)
        plt.close(fig)
    for family in FAMILIES:
        group = [r for r in rows if r["family"]==family]
        if not group:
            continue
        if family == "neural_curvature":
            group.sort(key=lambda r:("Full","Diagonal","First order").index(r["method"]))
        if family == "neural_ema":
            group.sort(key=lambda r:float(r["method"].split("=")[1]))
        with (out/f"{family}.csv").open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(group[0])); writer.writeheader(); writer.writerows(group)
        field = "validation_r2" if family in {"neural_ema","neural_cap"} else "external_r2"
        fig,ax = plt.subplots(figsize=(5,3.4),layout="constrained")
        ax.bar(range(len(group)),[r[field] for r in group],yerr=[r[field+"_sd"] for r in group],
               capsize=2,color="#659181",error_kw={"elinewidth":.7})
        ax.set_xticks(range(len(group)),[r["method"] for r in group],rotation=25,ha="right")
        ax.set_ylabel("Validation R2" if field=="validation_r2" else "MERFISH R2")
        ax.spines[["top","right"]].set_visible(False)
        for ext in ("pdf","png"):
            fig.savefig(out/f"{family}.{ext}",dpi=220)
        plt.close(fig)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",required=True,help="Directory containing completed neural runs")
    p.add_argument("--comparison",choices=["benchmark","curvature","ema","cap"],default="benchmark")
    p.add_argument("--output",required=True)
    args = p.parse_args(argv)
    report(args.results,args.output,args.comparison)


if __name__ == "__main__":
    main()

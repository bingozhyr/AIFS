"""Vector nearest-k figures grouped by task, with the matched points exported."""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
from .evaluation import summarize
from .validation import is_glm_result

LABELS = {"aifs_l0_sa_full":"AIFS-L0 (SA)","aifs_card_sa_full":"AIFS-Card (SA)",
          "aifs_l0_cim_full":"AIFS-L0 (CIM)","hc_lr0.01":"HC","lasso":"Lasso",
          "lasso_refit":"Lasso refit","top_weight":"Full-weight top-k refit","mrmr":"mRMR"}
CURVATURE_LABELS = {"aifs_l0_sa_full":"Full","aifs_l0_sa_diagonal":"Diagonal",
                    "aifs_l0_sa_first_order":"First order"}


def plot_results(root, output, targets=(3,5,10,20,30,50,75,100,200,300), external=None,
                 comparison="benchmark"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    if comparison not in {"benchmark", "curvature"}:
        raise ValueError("comparison must be benchmark or curvature")
    for path in Path(root).rglob("result.json"):
        row = json.loads(path.read_text())
        if "train_score" not in row or not is_glm_result(row):
            continue
        if comparison == "benchmark" and row.get("curvature", "full") != "full":
            continue
        if comparison == "curvature" and (row["method"] != "aifs_l0" or row["backend"] != "sa"):
            continue
        if row["method"].startswith("aifs"):
            row["method"] += "_"+row["backend"]+"_"+row["curvature"]
        elif row["method"] == "hc":
            row["method"] += f"_lr{row['learning_rate']:g}"
        rows.append(row)
    if not rows:
        raise ValueError("No completed GLM results found")
    matched = summarize(rows, targets)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "selected_points.json").write_text(json.dumps(matched, indent=2)+"\n")
    by_task = defaultdict(list)
    for r in matched:
        by_task[r["task"]].append(r)
    for task, task_rows in sorted(by_task.items()):
        if external and not any(external in r["external"] for r in task_rows):
            continue
        fig, ax = plt.subplots(figsize=(5, 3.6), layout="constrained")
        metric = "macro_f1" if task not in {"cbmc", "pbmc"} else "pearsonr" if external else "r2"
        colors = plt.get_cmap("tab10")
        for i, method in enumerate(sorted(set(r["method"] for r in task_rows))):
            xs, ys, sd, valid = [], [], [], []
            for target in targets:
                group = [r for r in task_rows if r["method"]==method and r["target_k"]==target]
                if external:
                    group = [r for r in group if external in r["external"]]
                if not group:
                    continue
                values = [(r["external"][external] if external else r["internal"])[metric] for r in group]
                if any(v is None for v in values):
                    continue
                xs.append(np.mean([r["k"] for r in group])); ys.append(np.mean(values))
                sd.append(np.std(values, ddof=1) if len(values)>1 else 0)
                valid.append(all(r["matched"] for r in group))
            color = colors(i % 10)
            labels = CURVATURE_LABELS if comparison=="curvature" else LABELS
            ax.plot(xs, ys, color=color, label=labels.get(method,method), lw=1.7 if method.startswith("aifs") else 1)
            ax.fill_between(xs, np.array(ys)-sd, np.array(ys)+sd, color=color, alpha=.12)
            for x, y, solid in zip(xs, ys, valid):
                ax.plot(x, y, "o", mec=color, mfc=color if solid else "white", ms=4)
        ax.set_xscale("log")
        ax.set(xlabel="Actual mean selected features", ylabel=metric,
               title=f"{task}: {external or 'Internal Test'}")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7)
        fig.savefig(output / f"{task}.pdf")
        fig.savefig(output / f"{task}.png", dpi=220)
        plt.close(fig)

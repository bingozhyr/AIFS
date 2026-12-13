"""Panel complementarity, target association and conditional random controls."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from .data import load_fold
from .validation import is_glm_result


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:8], 'little')


def bh(p):
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    order = np.flatnonzero(np.isfinite(p))
    order = order[np.argsort(p[order])]
    q[order] = np.minimum(1, np.minimum.accumulate(
        (p[order] * len(order) / np.arange(1, len(order)+1))[::-1])[::-1])
    return q


def correlation(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    x, y = x-x.mean(0), y-y.mean(0)
    den = np.sqrt((x*x).sum(0)[:, None] * (y*y).sum(0)[None, :])
    return np.divide(x.T@y, den, out=np.full(den.shape, np.nan), where=den > 1e-15)


def cohens_d(x, y, classes):
    out = np.full((x.shape[1], len(classes)), np.nan)
    for j, label in enumerate(classes):
        a, b = x[y == label], x[y != label]
        if min(len(a), len(b)) < 2:
            continue
        var = ((len(a)-1)*a.var(0, ddof=1) + (len(b)-1)*b.var(0, ddof=1))/(len(a)+len(b)-2)
        out[:, j] = np.divide(a.mean(0)-b.mean(0), np.sqrt(var),
            out=np.full(x.shape[1], np.nan), where=var > 1e-15)
    return out


def maxabs(values):
    out = np.full(len(values), np.nan)
    good = np.isfinite(values).any(1)
    out[good] = np.nanmax(np.abs(values[good]), axis=1)
    return out


def read_panels(path):
    frame = pd.read_csv(path, keep_default_na=False)
    required = {'task', 'method', 'fold', 'target_k', 'gene'}
    if not required <= set(frame):
        raise ValueError(f'Panel CSV requires columns: {sorted(required)}')
    for col in ['fold', 'target_k']:
        values = pd.to_numeric(frame[col], errors='raise')
        if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
            raise ValueError('Fold and target budget must be nonnegative integers')
        frame[col] = values.astype(int)
    if frame.duplicated(list(required)).any() or (frame.gene == '').any():
        raise ValueError('Panel genes must be unique within each task/method/fold/budget')
    return frame


def panel_sets(frame):
    return {key: set(rows.gene) for key, rows in frame.groupby(['task', 'method', 'fold', 'target_k'])}


def export_panels(results, output, target_k=10):
    from .evaluation import summarize
    rows, neural, exported = [], [], []
    root = Path(results)
    for p in root.rglob('result.json'):
        row = json.loads(p.read_text())
        row['_directory'] = str(p.parent)
        if 'train_score' in row:
            if not is_glm_result(row):
                continue
            if row['method'] == 'aifs_l0':
                row['method'] = ('aifs_cim_penalty' if row['backend']=='cim' else
                                 'aifs_penalty_'+row['curvature'])
            elif row['method'] == 'aifs_card':
                row['method'] = 'aifs_card_full'
            elif row['method'] == 'hc':
                row['method'] += f"_lr{row['learning_rate']:g}"
            else:
                row['method'] = {'top_weight':'full_weight_topk_refit',
                                 'mrmr':'mrmr_mid_refit'}.get(row['method'],row['method'])
            rows.append(row)
        elif 'selected' in row and (p.parent/'selected_genes.npy').exists():
            cfg = json.loads((p.parent/'request.json').read_text())['config']
            if row['method'] == 'aifs':
                row['method'] = 'AIFS-SA (14-bit precision)' if cfg['backend']=='split_sa' else 'AIFS'
                if cfg.get('curvature','full')!='full':row['method'] += '_'+cfg['curvature']
            else:
                row['method'] = {'fae':'FAE','stg':'STG','reconst':'ReconST','lassonet':'LassoNet','hvg':'HVG'}[row['method']]
            neural.append(row)
    for row in summarize(rows,[target_k]) if rows else []:
        with np.load(Path(row['_directory'])/'predictor.npz',allow_pickle=False) as model:
            genes = model['feature_names'][model['support'].astype(bool)].astype(str)
        exported.extend(dict(task=row['task'],method=row['method'],fold=row['fold'],
            target_k=target_k,gene=g) for g in genes)
    seen = set()
    for row in neural:
        key = row['method'], row['fold']
        if key in seen:
            raise ValueError('Multiple neural configurations share a method/fold; select one before export')
        seen.add(key)
        genes = np.load(Path(row['_directory'])/'selected_genes.npy',allow_pickle=False).astype(str)
        exported.extend(dict(task='neural',method=row['method'],fold=row['fold'],
            target_k=len(genes),gene=g) for g in genes)
    if not exported:
        raise ValueError('No selected panels were found')
    frame = pd.DataFrame(exported)
    if frame.duplicated(['task','method','fold','target_k','gene']).any():
        raise ValueError('Multiple neural configurations share a method/fold; select one before export')
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(output,index=False)


def compare_panels(panels, data_root, output, *, reference='full_weight_topk_refit',
                   methods=('aifs_penalty_full',), target_k=10, draws=20000):
    """Analyze fixed panels using the AIFS-union minus baseline-union gene set."""
    if draws < 2:
        raise ValueError('At least two random draws are required')
    frame = read_panels(panels)
    frame = frame[frame.target_k == target_k]
    if frame.empty:
        raise ValueError('No panels at the requested budget')
    sets = panel_sets(frame)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    rows, genes, populations, frequencies, enrichment, overlaps = [], [], [], [], [], []
    aggregates = {}
    for task, task_frame in frame.groupby('task'):
        folds = sorted(task_frame.fold.unique())
        required_methods = [reference, *methods]
        for method in required_methods:
            if any((task, method, f, target_k) not in sets for f in folds):
                raise ValueError(f'Missing paired panels: {task}/{method}')
        baseline = set().union(*(sets[task, reference, f, target_k] for f in folds))
        union = {m: set().union(*(sets[task, m, f, target_k] for f in folds)) for m in methods}
        extras = {m: values-baseline for m, values in union.items()}
        candidates = set()
        for fold in folds:
            folder = Path(data_root)/task/f'fold_{fold}'
            arrays = load_fold(folder)
            names = arrays['feature_names'].astype(str)
            index = {g: i for i, g in enumerate(names)}
            candidates.update(names)
            for method in required_methods:
                if not sets[task, method, fold, target_k] <= set(names):
                    raise ValueError('Support and candidate feature order do not match')
            meta = json.loads((folder/'metadata.json').read_text())
            classification = bool(meta.get('class_names'))
            labels = meta.get('class_names') if classification else meta.get('target_names')
            xt, yt = arrays['x_train'], arrays['y_train']
            classes = np.unique(yt) if classification else None
            labels = labels or list(map(str, classes if classification else range(yt.shape[1])))
            sources = [('train', xt, yt), ('internal_test', arrays['x_test'], arrays['y_test'])]
            sources += [(key[:-2], val, arrays[key[:-2]+'_y']) for key, val in arrays.items()
                        if key.startswith('external_') and key.endswith('_x')]
            for cohort, x, y in sources:
                x, y = np.asarray(x, dtype=float), np.asarray(y)
                known = np.isin(y, classes) if classification else np.ones(len(y), dtype=bool)
                populations.append(dict(task=task, fold=int(fold), cohort=cohort,
                    total_cells=len(y), used_cells=int(known.sum())))
                x, y = x[known], y[known]
                if len(y) < 2:
                    raise ValueError('Insufficient evaluation cells')
                values = cohens_d(x, y, classes) if classification else correlation(x, y)
                strength = maxabs(values)
                for i, gene in enumerate(names):
                    for j, label in enumerate(labels):
                        genes.append(dict(task=task, fold=int(fold), cohort=cohort,
                            gene=gene, target=label, association=values[i, j],
                            metric='cohens_d' if classification else 'pearson_r'))
                pool = [i for i, g in enumerate(names) if g not in baseline and np.isfinite(strength[i])]
                # Sort pool by gene, matching the archived conditional-randomization protocol.
                pool.sort(key=lambda i: names[i])
                cache = {}
                for method in methods:
                    selected = sorted(sets[task, method, fold, target_k] & extras[method])
                    ids = [index[g] for g in selected if np.isfinite(strength[index[g]])]
                    if not ids:
                        continue
                    n = len(ids)
                    if n > len(pool):
                        raise ValueError('Random-control candidate pool is too small')
                    if n not in cache:
                        seed_task = {'pbmc':'pbmc_protein'}.get(task, task)
                        rng = np.random.default_rng(stable_seed(seed_task, int(fold), cohort,
                            reference, n, tuple(pool)))
                        cache[n] = np.array([strength[rng.choice(pool, n, replace=False)].mean()
                                             for _ in range(draws)])
                    null, observed = cache[n], float(strength[ids].mean())
                    rows.append(dict(task=task, method=method, fold=int(fold), cohort=cohort,
                        target_k=target_k, genes=n, observed=observed, random_mean=null.mean(),
                        random_sd=null.std(ddof=1), p=(1+(null>=observed).sum())/(draws+1)))
                    aggregates.setdefault((task, method, cohort), []).append((observed, null))
        for method in methods:
            for gene in sorted(union[method]):
                count = sum(gene in sets[task, method, f, target_k] for f in folds)
                frequencies.append(dict(task=task, method=method, gene=gene, selected_folds=count,
                    total_folds=len(folds), strict_extra=gene in extras[method]))
            enrichment.append(dict(task=task, method=method, genes=sorted(extras[method]),
                background=sorted(candidates), reference=reference, target_k=target_k))
            for i, a in enumerate(folds):
                for b in folds[i+1:]:
                    x, y = sets[task, method, a, target_k], sets[task, method, b, target_k]
                    overlaps.append(dict(task=task, method=method, fold_a=int(a), fold_b=int(b),
                        jaccard=len(x&y)/len(x|y) if x|y else np.nan))
    summary = []
    for (task, method, cohort), values in aggregates.items():
        obs = np.mean([v[0] for v in values]); null = np.mean([v[1] for v in values], axis=0)
        summary.append(dict(task=task, method=method, cohort=cohort, nonempty_folds=len(values),
            observed=obs, random_mean=null.mean(), random_sd=null.std(ddof=1),
            p=(1+(null>=obs).sum())/(draws+1)))
    if summary:
        for row, q in zip(summary, bh([r['p'] for r in summary])):
            row['q'] = q
    for name, values in [('association',genes),('random_controls_by_fold',rows),
        ('random_controls_summary',summary),('populations',populations),
        ('gene_frequency',frequencies),('support_stability',overlaps)]:
        pd.DataFrame(values).to_csv(out/f'{name}.csv', index=False)
    (out/'enrichment_sets.json').write_text(json.dumps(enrichment, indent=2)+'\n')
    return summary

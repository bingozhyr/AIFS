"""Observed-expression spatial and taxonomy statistics, independent of training."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from .biology import read_panels


def section_graph(coordinates, sections, k=15):
    coordinates, sections = np.asarray(coordinates, dtype=float), np.asarray(sections)
    if coordinates.ndim != 2 or len(coordinates) != len(sections) or not np.isfinite(coordinates).all() or k < 1:
        raise ValueError('Invalid spatial coordinates or k')
    rows, cols, weights = [], [], []
    for section in np.unique(sections):
        ids = np.flatnonzero(sections == section)
        if len(ids) < 2:
            raise ValueError('Every section requires at least two cells')
        count = min(k, len(ids)-1)
        indices = NearestNeighbors(n_neighbors=count+1, n_jobs=1).fit(coordinates[ids]).kneighbors(coordinates[ids],return_distance=False)
        # Remove self explicitly, including tied coordinates.
        for i, neighbors in enumerate(indices):
            neighbors = neighbors[neighbors != i][:count]
            rows.extend([ids[i]]*count); cols.extend(ids[neighbors]); weights.extend([1/count]*count)
    return sparse.csr_matrix((weights,(rows,cols)),shape=(len(sections),len(sections)))


def cached_graph(neighbors, sections, k=15):
    neighbors, sections = np.asarray(neighbors), np.asarray(sections)
    if neighbors.ndim != 2 or len(neighbors) != len(sections) or not 1 <= k <= neighbors.shape[1]:
        raise ValueError('Incompatible spatial neighbor cache')
    selected = neighbors[:,:k]
    if selected.dtype.kind not in 'iu' or (selected<0).any() or (selected>=len(sections)).any():
        raise ValueError('Spatial indices must be in-range integers')
    if (selected == np.arange(len(sections))[:,None]).any() or (sections[selected] != sections[:,None]).any():
        raise ValueError('Self edges or cross-section edges in spatial graph')
    return sparse.csr_matrix((np.full(selected.size,1/k), selected.reshape(-1),
        np.arange(0,selected.size+1,k)),shape=(len(sections),len(sections)))


def moran_by_gene(expression, graph, sections, block_size=32):
    """Section-centered, pooled directed row-standardized Moran I, not mean section I."""
    sections = np.asarray(sections)
    if graph.shape != (len(expression),len(expression)) or len(sections) != len(expression):
        raise ValueError('Graph, expression and section ordering differ')
    if block_size < 1 or (graph.data < 0).any() or not np.allclose(np.asarray(graph.sum(1)).ravel(),1):
        raise ValueError('Graph must be nonnegative and row standardized')
    coo = graph.tocoo()
    if (coo.row == coo.col).any() or (sections[coo.row] != sections[coo.col]).any():
        raise ValueError('Graph contains self or cross-section edges')
    groups = [np.flatnonzero(sections == s) for s in np.unique(sections)]
    result = np.full(expression.shape[1],np.nan)
    for first in range(0,expression.shape[1],block_size):
        z = np.array(expression[:,first:first+block_size],dtype=np.float64)
        if not np.isfinite(z).all():
            raise ValueError('Expression contains nonfinite values')
        for ids in groups:
            z[ids] -= z[ids].mean(0)
        numerator = (z*(graph@z)).sum(0)
        denominator = (z*z).sum(0)
        result[first:first+block_size] = np.divide(numerator,denominator,
            out=np.full(z.shape[1],np.nan),where=denominator>0)
    return result


def eta_squared(x, labels):
    total_sum = x.sum(0,dtype=np.float64)
    correction = total_sum*total_sum/len(x)
    total = np.maximum(np.einsum('ij,ij->j',x,x,dtype=np.float64)-correction,0)
    between = np.zeros(x.shape[1])
    for label in np.unique(labels):
        group = x[labels == label]
        sums = group.sum(0,dtype=np.float64)
        between += sums*sums/len(group)
    return np.divide(np.maximum(between-correction,0),total,out=np.zeros_like(total),where=total>0)


def taxonomy_seeds(count=50):
    if count < 1:
        raise ValueError('At least one resampling seed is required')
    seeds = [20260724]
    i = 0
    while len(seeds) < count:
        payload = f'20260726|balanced_taxonomy|{i}'.encode()
        seed = int.from_bytes(hashlib.sha256(payload).digest()[:4],'little') & 0x7fffffff
        if seed not in seeds:
            seeds.append(seed)
        i += 1
    return seeds


def _balanced_groups(sections, labels, minimum):
    sections, labels = np.asarray(sections), np.asarray(labels)
    if minimum < 1 or sections.ndim != 1 or labels.ndim != 1 or len(sections) != len(labels) or not len(labels):
        raise ValueError('Positive stratum sizes and aligned one-dimensional labels are required')
    _, section_ids = np.unique(sections,return_inverse=True)
    _, label_ids = np.unique(labels,return_inverse=True)
    n_labels = int(label_ids.max())+1
    keys = section_ids*n_labels+label_ids
    counts = np.bincount(keys,minlength=(int(section_ids.max())+1)*n_labels).reshape(-1,n_labels)
    eligible = np.flatnonzero((counts >= minimum).all(0))
    if not len(eligible):
        raise ValueError('No taxonomy labels meet the per-section cell minimum')
    # Stable sorting retains ascending cell order and the original RNG draw order.
    order = np.argsort(keys,kind='stable')
    starts = np.r_[0,np.cumsum(counts.ravel())]
    return [order[starts[s*n_labels+l]:starts[s*n_labels+l+1]]
            for s in range(len(counts)) for l in eligible]


def _sample_groups(groups, seed, cap):
    if cap < 1:
        raise ValueError('Positive stratum cap required')
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([np.sort(rng.choice(pool,cap,replace=False))
        if len(pool)>cap else pool for pool in groups]))


def balanced_indices(sections, labels, seed, *, minimum=20, cap=100):
    return _sample_groups(_balanced_groups(sections,labels,minimum),seed,cap)


def panel_indices(frame, ids, symbols):
    if frame.empty or frame.task.nunique() != 1:
        raise ValueError('Supply panels for one neural task')
    result = {}
    for key, rows in frame.groupby(['method','fold']):
        if rows.target_k.nunique() != 1:
            raise ValueError('Select one budget per method/fold before spatial analysis')
        genes = set(rows.gene)
        match = np.isin(ids,list(genes)) | np.isin(symbols,list(genes))
        if not genes <= set(ids)|set(symbols) or match.sum() != len(genes):
            raise ValueError(f'Panel genes must map one-to-one to expression columns: {key}')
        result[key] = np.flatnonzero(match)
    return result


def analyze(data, panels, output, *, k=15, seeds=50, minimum=20, cap=100):
    root, out = Path(data), Path(output)
    out.mkdir(parents=True,exist_ok=True)
    expression = np.load(root/'expression.npy',allow_pickle=False,mmap_mode='r')
    symbols = np.load(root/'gene_symbols.npy',allow_pickle=False).astype(str)
    ids = np.load(root/'feature_names.npy',allow_pickle=False).astype(str)
    metadata = pd.read_csv(root/'metadata.csv',keep_default_na=False)
    sections = metadata.brain_section_label.astype(str).to_numpy()
    if expression.shape != (len(metadata),len(symbols)):
        raise ValueError('Metadata and expression alignment mismatch')
    if (root/'neighbors.npy').exists():
        graph = cached_graph(np.load(root/'neighbors.npy',allow_pickle=False),sections,k)
    else:
        graph = section_graph(metadata[['x','y']].to_numpy(),sections,k)
    moran = moran_by_gene(expression,graph,sections)
    per_gene = pd.DataFrame(dict(feature_index=np.arange(len(symbols)),gene_id=ids,gene_symbol=symbols,moran_k15=moran))
    per_gene = per_gene.rename(columns={'moran_k15':f'moran_k{k}'})
    frame = read_panels(panels)
    panels_by_fold = panel_indices(frame,ids,symbols)
    details, sample_info = [], []
    for level in ['class','subclass','supertype','cluster']:
        labels = pd.factorize(metadata[level].astype(str),sort=True)[0]
        groups = _balanced_groups(sections,labels,minimum)
        means = np.zeros(len(symbols))
        for i, seed in enumerate(taxonomy_seeds(seeds)):
            chosen = _sample_groups(groups,seed,cap)
            values = eta_squared(np.asarray(expression[chosen],dtype=np.float32),labels[chosen])
            means += values/seeds
            sample_info.append(dict(level=level,seed_index=i,seed=seed,cells=len(chosen),labels=len(np.unique(labels[chosen]))))
            for (method,fold), indices in panels_by_fold.items():
                details.append(dict(method=method,fold=int(fold),level=level,seed_index=i,
                    eta2=float(values[indices].mean())))
        per_gene[f'eta2_{level}_mean'] = means
    folds = []
    for (method,fold), indices in panels_by_fold.items():
        folds.append(dict(method=method,fold=int(fold),k=len(indices),moran=float(np.mean(moran[indices])),
            **{f'eta2_{level}':float(per_gene[f'eta2_{level}_mean'].to_numpy()[indices].mean())
               for level in ['class','subclass','supertype','cluster']}))
    per_gene.to_csv(out/'per_gene.csv',index=False)
    pd.DataFrame(sample_info).to_csv(out/'taxonomy_sampling.csv',index=False)
    pd.DataFrame(details).to_csv(out/'taxonomy_by_seed.csv',index=False)
    pd.DataFrame(folds).to_csv(out/'metrics_by_fold.csv',index=False)
    pd.DataFrame(folds).groupby('method').agg({c:['mean','std'] for c in folds[0] if c not in ['method','fold']}).to_csv(out/'summary.csv')
    return folds


def plot_metrics(table, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frame = pd.read_csv(table)
    metrics = [x for x in ['moran','eta2_class','eta2_subclass','eta2_supertype','eta2_cluster','neural_terms'] if x in frame]
    if not metrics:
        if not {'observed','random_mean','random_sd'}<=set(frame):
            raise ValueError('No recognized biology metrics')
        fig,ax=plt.subplots(figsize=(max(6,len(frame)*.45),3.5))
        x=np.arange(len(frame))
        ax.bar(x-.18,frame.observed,width=.36,label='Selected additional genes',color='#659080')
        ax.bar(x+.18,frame.random_mean,width=.36,yerr=frame.random_sd,capsize=2,label='Matched random sets',color='#b8b8b8')
        labels=[': '.join(str(r[k]) for k in ['task','cohort'] if k in r) for r in frame.to_dict('records')]
        ax.set_xticks(x,labels,rotation=55,ha='right');ax.set_ylabel('Mean maximum absolute association')
        ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False);fig.tight_layout()
        out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(out.with_suffix('.pdf'),bbox_inches='tight');fig.savefig(out.with_suffix('.png'),dpi=250,bbox_inches='tight');plt.close(fig)
        return
    fig, axes = plt.subplots(len(metrics),1,figsize=(6,3.2*len(metrics)),squeeze=False)
    for ax, metric in zip(axes[:,0],metrics):
        grouped = frame.groupby('method')[metric].agg(['mean','std'])
        ax.bar(np.arange(len(grouped)),grouped['mean'],yerr=grouped['std'].fillna(0),capsize=3,color='#718d9b')
        ax.set_xticks(np.arange(len(grouped)),grouped.index,rotation=25,ha='right')
        ax.set_ylabel(metric)
        ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    out = Path(output); out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out.with_suffix('.pdf'),bbox_inches='tight')
    fig.savefig(out.with_suffix('.png'),dpi=250,bbox_inches='tight')
    plt.close(fig)


def plot_expression(data, genes, output, section=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(data)
    metadata = pd.read_csv(root/'metadata.csv')
    expression = np.load(root/'expression.npy',allow_pickle=False,mmap_mode='r')
    names = np.load(root/'gene_symbols.npy',allow_pickle=False).astype(str)
    chosen = np.ones(len(metadata),bool) if section is None else metadata.brain_section_label.astype(str).to_numpy()==str(section)
    if not chosen.any() or not {'x','y'} <= set(metadata):
        raise ValueError('Requested section or spatial coordinates are unavailable')
    # Separate physical sections instead of overlaying their coordinates.
    sections = sorted(metadata.loc[chosen,'brain_section_label'].astype(str).unique())
    fig, axes = plt.subplots(len(genes),len(sections),figsize=(4*len(sections),3.5*len(genes)),squeeze=False)
    for i,gene in enumerate(genes):
        matches = np.flatnonzero(names==gene)
        if len(matches)!=1:
            raise ValueError(f'Gene must map to one expression column: {gene}')
        for j,s in enumerate(sections):
            cells = metadata.brain_section_label.astype(str).to_numpy()==s
            values = np.asarray(expression[cells,matches[0]])
            ax = axes[i,j]
            art = ax.scatter(metadata.loc[cells,'x'],metadata.loc[cells,'y'],c=values,s=.4,
                cmap='YlOrBr',vmin=0,vmax=max(float(np.quantile(values,.98)),1e-8),rasterized=True)
            ax.set(title=f'{gene}: {s}',aspect='equal'); ax.set_axis_off()
            fig.colorbar(art,ax=ax,shrink=.65)
    fig.tight_layout(); out=Path(output); out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out.with_suffix('.pdf'),bbox_inches='tight'); fig.savefig(out.with_suffix('.png'),dpi=250,bbox_inches='tight')
    plt.close(fig)


def plot_umap(data, panels, output, fold=0, seed=20260724):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    import umap
    root=Path(data); out=Path(output); out.mkdir(parents=True,exist_ok=True)
    metadata=pd.read_csv(root/'metadata.csv',keep_default_na=False)
    expression=np.load(root/'expression.npy',allow_pickle=False,mmap_mode='r')
    symbols=np.load(root/'gene_symbols.npy',allow_pickle=False).astype(str)
    ids=np.load(root/'feature_names.npy',allow_pickle=False).astype(str)
    labels=pd.factorize(metadata['subclass'].astype(str),sort=True)[0]
    selected=balanced_indices(metadata.brain_section_label.astype(str).to_numpy(),labels,seed)
    frame=read_panels(panels); frame=frame[frame.fold==fold]
    panels_by_fold=panel_indices(frame,ids,symbols)
    methods=sorted(frame.method.unique())
    if not methods:
        raise ValueError('No panels for requested fold')
    fig,axes=plt.subplots((len(methods)+2)//3,3,figsize=(12,4*((len(methods)+2)//3)),squeeze=False)
    for ax,method in zip(axes.flat,methods):
        values=np.asarray(expression[np.ix_(selected,panels_by_fold[method,fold])],dtype=np.float32)
        values=StandardScaler(copy=False).fit_transform(values)
        components=min(50,values.shape[1]-1,len(values)-1)
        if components>=2:
            values=PCA(n_components=components,svd_solver='randomized',iterated_power=3,random_state=seed).fit_transform(values)
        coords=umap.UMAP(n_neighbors=30,min_dist=.25,n_components=2,metric='euclidean',
            random_state=seed,transform_seed=seed,low_memory=True).fit_transform(values)
        ax.scatter(coords[:,0],coords[:,1],c=labels[selected],s=1,cmap='turbo',rasterized=True)
        ax.set_title(method); ax.set_axis_off()
        # Use numeric file IDs: method names need not be filesystem-safe.
        np.savez_compressed(out/f'embedding_{methods.index(method)}.npz',coordinates=coords,
            cell_indices=selected,labels=labels[selected],method=np.asarray(method))
    for ax in list(axes.flat)[len(methods):]:ax.set_visible(False)
    fig.tight_layout(); fig.savefig(out/'umap.pdf'); fig.savefig(out/'umap.png',dpi=250); plt.close(fig)

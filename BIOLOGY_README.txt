Post-selection biological analysis
=================================

Three AIFS-only worked examples
------------------------------
examples/README.txt gives the complete training and aifs-example commands for
one regression, classification and neural reconstruction fold. Their recorded
analyses are in examples/analysis/. The GLM examples enrich the entire selected
panel against that fold's candidate genes. The neural example reports within-panel
taxonomy eta-squared, Moran I and neural-related enrichment.

Install
-------
  uv pip install --python .venv/bin/python -e '.[biology]'

All analyses operate on panels fixed by the training/model-selection workflow.
The panel CSV contract is: task, method, fold, target_k, gene. Gene identifiers
must match the prepared feature_names (neural gene symbols are also accepted).

Export panels from your training runs
------------------------------------
Train the desired methods using the commands in README.md, then export their
selected genes. For generalized-linear outputs:
  aifs-bio export-panels --results results --target-k 10 --output panels.csv
For neural-only outputs:
  aifs-bio export-panels --results results/neural --output neural_panels.csv
The neural export records the actual selected gene count in target_k; the
--target-k option controls nearest-budget selection for GLM results.

GLM model choice follows the same nearest-k, training-score and penalty tie
rules as the performance plotter. Neural runs must already represent one chosen
configuration per method/fold. Restrict the input results directory accordingly.
Use the exact method names in the exported CSV when specifying --methods and
--reference below. GLM exports use aifs_penalty_full for full-curvature AIFS-L0
and full_weight_topk_refit for top-weight refitting.

GLM associations, complementarity and random controls
-----------------------------------------------------
  aifs-bio panels --panels panels.csv \
    --data-root aifs-paper-data/prepared --output biology/glm \
    --target-k 10 --methods aifs_penalty_full \
    --reference full_weight_topk_refit --draws 20000

The strict additional set is the five-fold AIFS union minus the five-fold
baseline union. A gene
chosen by the baseline in any fold is therefore excluded. Associations are
maximum absolute RNA-protein Pearson r for regression, and maximum absolute
one-versus-rest Cohen d for classification. Unknown external truth labels are
excluded and cell counts are recorded. Training, internal tests and external
cohorts are reported separately.

For each nonempty fold-specific additional set, 20,000 same-size random sets
are drawn without replacement from eligible candidate genes outside the
baseline union. The same nonempty folds contribute to observed and random
aggregates. Empirical p=(1+exceedances)/(1+draws); BH correction is applied to
the summary comparisons in this invocation. Selecting a different family of
comparisons changes the BH-adjusted values. Aggregates use nonempty additional
sets. Outputs include per-gene associations,
fold and aggregate random controls, cell counts, gene recurrence, support
Jaccard stability and enrichment_sets.json.

  aifs-bio enrich-glm --sets biology/glm/enrichment_sets.json \
    --output biology/glm/enrichment --allow-network

  aifs-bio plot --table biology/glm/random_controls_summary.csv \
    --output figures/conditional_random_controls

This sends only gene symbols and the custom candidate background to g:Profiler.
The functional-enrichment background is the complete union of candidate genes.
Random controls use the baseline-excluded candidate pool. Human analysis uses GO:BP,
GO:MF, GO:CC and Reactome with g:Profiler FDR<=0.05. Requests, responses and
database versions are retained. --allow-network enables query submission.
Changing a cached query requires a new directory. All query results are retained.

Neural enrichment
-----------------
Use the same 1,122-gene background and mouse GO:BP, Reactome, KEGG and
WikiPathways for every method. AIFS-specific means significant for full AIFS and absent
from the union of the five baseline significant-term sets in the same fold.
Every comparison requires all matched baseline folds.
Term counts use the original descriptive neural/synaptic keyword pattern.
Term recurrence is counted across support folds. Related GO terms can share
genes and functions. Plot error bars show standard deviations across folds.

Generate the request and manifest from neural_panels.csv
using the following Python snippet. It maps feature IDs to the supplied mouse
symbols and uses all 1,122 candidate genes as the background:

  from pathlib import Path
  import json
  import numpy as np
  import pandas as pd

  data = Path('aifs-paper-data/biology/neural')
  ids = np.load(data / 'feature_names.npy', allow_pickle=False).astype(str)
  symbols = np.load(data / 'gene_symbols.npy', allow_pickle=False).astype(str)
  symbol_of = dict(zip(ids, symbols))
  background = sorted(set(symbols))
  panels = pd.read_csv('neural_panels.csv', keep_default_na=False)
  panels = panels[panels.task == 'neural']
  queries, manifest = {}, []
  for i, ((method, fold), panel) in enumerate(panels.groupby(['method', 'fold'])):
      query = f'panel_{i}'
      genes = sorted({symbol_of.get(str(g), str(g)) for g in panel.gene})
      assert genes and set(genes) <= set(background)
      queries[query] = genes
      manifest.append(dict(query=query, method=method, fold=int(fold)))
  assert queries
  request = dict(organism='mmusculus', query=queries, background=background,
                 sources=['GO:BP', 'REAC', 'KEGG', 'WP'])
  Path('neural_request.json').write_text(json.dumps(request, indent=2))
  Path('neural_manifest.json').write_text(json.dumps(manifest, indent=2))

Then submit and summarize:
  aifs-bio enrich --request neural_request.json \
    --output biology/new_neural_query --allow-network
  aifs-bio enrich-summary --response biology/new_neural_query/response.json \
    --manifest neural_manifest.json --output biology/new_neural_enrichment \
    --reference AIFS --baselines FAE STG ReconST LassoNet HVG

Each reference fold needs the corresponding baseline panels.
Use --reference 'AIFS-SA (14-bit precision)' for newly exported 14-bit AIFS.
The CSV method names and manifest method names must match exactly.
Online queries send gene lists, background and analysis settings to g:Profiler;
expression matrices and cell-level metadata remain local. A new output directory
keeps each analysis request and response together for later reuse.

Moran I, taxonomy and spatial displays
--------------------------------------
  aifs-bio spatial --data aifs-paper-data/biology/neural \
    --panels neural_panels.csv --output biology/spatial --k 15 --seeds 50
  aifs-bio plot --table biology/spatial/metrics_by_fold.csv --output figures/biology
  aifs-bio expression --data aifs-paper-data/biology/neural \
    --genes Ptk2b Crym Slc17a7 --section Zhuang-ABCA-4.003 --output figures/spatial
  aifs-bio umap --data aifs-paper-data/biology/neural \
    --panels neural_panels.csv --output figures/umap --fold 3

Moran I uses observed MERFISH expression. A directed
15-neighbor graph is row-normalized within sections; expression is centered
within each section and the pooled numerator is divided by the pooled centered
sum of squares, weighting sections by their centered sums of squares. The archived
neighbor indices preserve the original neighbor choices, including distance
ties. When no cache is supplied, section_graph builds a CPU nearest-neighbor
graph. Self and cross-section edges are rejected. Constant genes yield NaN.
Gene blocks bound memory. --k 8 is available as a sensitivity check.

Taxonomy eta-squared uses observed expression for class, subclass, supertype
and cluster. Labels must occur at least 20 times per section. At most 100 cells
are sampled in each section-by-label stratum. The original deterministic
50-seed sequence is retained. Gene statistics are averaged across seeds, then
across selected genes; reported variability across methods is across five
support folds. Single-fold outputs contain that fold's statistics; five-fold
summaries require panels from all five folds.

UMAP uses the same balanced subclass sample, seed 20260724, z-scoring, randomized
PCA (up to 50 components, iterated_power=3), UMAP n_neighbors=30/min_dist=0.25. Each method has
its own embedding; coordinates are not aligned across methods. Coordinates,
sample indices and labels are saved. Spatial plots show sections separately.
All figures have PDF and PNG outputs.

Use a separate output directory for each panel collection.

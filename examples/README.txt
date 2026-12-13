AIFS single-fold training and analysis examples
==============================================

Exactly three completed runs are supplied, one per modeling scenario. Fold
numbers are zero-based. All three use full-precision Kaiwu FastSA with one
CPU solver thread. The neural predictor is trained with CUDA.

  regression_cbmc_fold3.json          CBMC, fold 3, AIFS-L0
  classification_pancreas_fold0.json  Pancreas, fold 0, AIFS-L0
  neural_reconstruction_fold3.json    scRNA-to-MERFISH, fold 3, AIFS-Card

Each JSON combines the saved configuration, execution environment, full recorded
training trajectory and the final evaluation of that single run. Numeric values
come from completed runs; source_sha256 identifies the original input records.
Training commands generate model weights and checkpoint files locally.
Each corresponding analysis/ subdirectory contains selected genes,
numeric analysis tables, g:Profiler responses, and PNG/PDF figures.

GLM records start at full-feature initialization and include every alternating
iteration through the 32-step patience stop, including continuous-fit diagnostics
and solver metadata. The final model is selected by the best training objective.

The neural record starts from the shared final 1800-epoch full-feature AE
checkpoint. It includes initial validation metrics, every one of the 50
alternating rounds, all 2400 sequential QUBO updates, all 250 fixed-support
epoch entries, and the validation-selected checkpoint's final evaluation.
Validation is recorded at the original evaluation cadence. The original run
recording begins at feature selection. Checkpoint names in the history identify
the original selection steps.

Run the three examples
----------------------
From the code directory, with the companion archive extracted as aifs-paper-data:

  aifs glm --data aifs-paper-data/prepared/cbmc/fold_3 --output results/glm/aifs_cbmc_fold3 --task cbmc --fold 3 --method aifs_l0 --backend sa --penalty 0.07498942093324558 --seed 427367561 --threads 1 --record-performance

  aifs glm --data aifs-paper-data/prepared/pancreas/fold_0 --output results/glm/aifs_pancreas_fold0 --task pancreas --fold 0 --method aifs_l0 --backend sa --penalty 0.01539926526059492 --seed 1852604614 --threads 1 --record-performance

  aifs neural --config configs/neural.json --data aifs-paper-data/prepared/neural/fold_3 --output results/neural/aifs_fold3 --method aifs --fold 3 --backend sa --device cuda

The neural command performs full-feature pretraining before feature selection
and writes initialization.pt for same-fold reuse. To start from an existing
same-fold final pretraining checkpoint, add --initialization PATH. The recorded
example used this shared-checkpoint workflow; its checksum is stored in request.
These records illustrate the output structure and training progression of one
run per scenario. README.md gives separate commands for all baseline methods.

Install AIFS using the root README.md first. The included CPU FastSA runtime
supports both full-precision and 14-bit SA on Linux x86-64 with CPython 3.11;
local SA requires neither a separate Kaiwu installation nor account activation.

Analyze your completed runs
---------------------------
The standard requirements.txt includes the analysis and plotting dependencies.
--allow-network authorizes sending gene symbols, candidate backgrounds and
enrichment settings to g:Profiler. Expression matrices and cell metadata remain
local. Each output directory stores the database version and raw response.

  aifs-example --scenario regression --run results/glm/aifs_cbmc_fold3 --data aifs-paper-data/prepared/cbmc/fold_3 --output analysis/regression --allow-network

  aifs-example --scenario classification --run results/glm/aifs_pancreas_fold0 --data aifs-paper-data/prepared/pancreas/fold_0 --output analysis/classification --allow-network

  aifs-example --scenario neural --run results/neural/aifs_fold3 --data aifs-paper-data/biology/neural --output analysis/neural --allow-network

The GLM figures show actual selected k and internal-test R2 or macro-F1 at
each iteration, plus performance versus actual k. These are single fixed-penalty
trajectories. Internal-test metrics provide diagnostics; the training objective
selects the checkpoint. All iterations, including
the stopping-patience tail, are retained in the numerical training tables.

The neural figures show validation R2 and gene count during alternating and
fixed-support training, taxonomy eta-squared at four label levels, the selected
genes' Moran I distribution, and significant neural-related enrichment terms.
Final MERFISH reconstruction performance is recorded separately in summary.json.
Taxonomy statistics average 50 balanced resamples within this one fold.

All enrichment queries use the entire selected panel and its candidate gene
background (1000 GLM genes or 1122 neural genes), g:Profiler FDR correction and
q <= 0.05. The GLM sources are GO:BP, GO:MF, GO:CC and Reactome; neural sources
are GO:BP, Reactome, KEGG and WikiPathways. neural_terms.csv applies the same
descriptive neural/synaptic keyword filter as enrichment.py. These are enriched
terms in the AIFS panel.
An empty significant_terms.csv with its header represents a completed query
with no significant terms. Figures show this outcome explicitly.

Inspect the supplied outputs without training
--------------------------------------------
Open the PNG/PDF figures under examples/analysis/regression, classification or
neural. summary.json contains the single-run metrics; training_curve.csv contains
the plotted trajectory. To regenerate the figures from these saved tables:

  aifs-example --render-only --output examples/analysis/regression
  aifs-example --render-only --output examples/analysis/classification
  aifs-example --render-only --output examples/analysis/neural

These rendering commands use only the saved tables and plotting dependencies,
and work offline. A new enrichment query uses the live annotation database; the supplied
responses preserve the example's annotation snapshot. Training runs generate
their own selected panels, which are then used by the analysis commands above.

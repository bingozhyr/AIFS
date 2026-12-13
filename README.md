# AIFS

**Alternating Ising Feature Selection** for generalized-linear prediction and scRNA-to-MERFISH neural reconstruction.

Train one model on one fold, evaluate its selected gene panel, and run downstream biological analyses. Three complete AIFS examples include training records, analysis tables and figures.

| Item | Details |
| :--- | :--- |
| Release | **1.5.11** |
| Main command | `aifs` |
| Platform | Linux x86-64, CPython 3.11 |
| Local QUBO solver | Bundled Kaiwu CPU FastSA; no separate SDK installation or activation |
| Neural training | CPU by default; CUDA optional |
| Data | [Download prepared experimental data (Zenodo)](https://doi.org/10.5281/zenodo.25151160); see [Data Guide](DATA_README.txt) |

[Install](#installation) | [Quick Start](#quick-start) | [GLM](#generalized-linear-models) | [Neural](#neural-reconstruction) | [Analysis](#analysis-and-plots) | [Reference](#reference)

## Installation

Run from the code directory in a fresh environment. The native solver requires **Python 3.11 on Linux x86-64**.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -e .
source .venv/bin/activate
aifs --help
```

For CUDA training, install the appropriate [PyTorch build](https://pytorch.org/get-started/locally/) instead of the CPU build above, then use `--device cuda`. QUBO solving and precision adaptation always run on CPU.

<details>
<summary>Alternative installation and optional dependencies</summary>

You can use `python -m venv .venv`, activate it, and replace `uv pip` with `python -m pip`. `requirements.txt` installs the complete workflow without runtime version pins. For a smaller installation, choose the features you need:

| Installation | Functionality |
| :--- | :--- |
| `pip install -e .` | Core GLM fits on prepared inputs |
| `pip install -e '.[gates]'` | Hard-concrete gates |
| `pip install -e '.[precision]'` | Precision-limited QUBO adaptation |
| `pip install -e '.[neural]'` | All neural methods |
| `pip install -e '.[data]'` | Raw-input preprocessing |
| `pip install -e '.[biology]'` | Enrichment, taxonomy, Moran's I and spatial figures |
| `pip install -e '.[plots]'` | Performance plots and neural reports |
| `pip install -e '.[test]'` | Synthetic tests |

Extras can be combined, for example `pip install -e '.[neural,data,biology,plots]'`. Python 3.11 is the native ABI requirement; `setuptools >=77` is a build requirement. Runtime libraries remain unpinned.

</details>

## Quick Start

### 1. Prepare the data

Download the processed experimental data archive, `aifs-paper-data-1.1.0.tar.gz`, from [Zenodo](https://doi.org/10.5281/zenodo.25151160), then extract it beside this README. See the [Data Guide](DATA_README.txt) for archive contents and preprocessing details.

```bash
tar -xzf aifs-paper-data-1.1.0.tar.gz
aifs-bio verify-data --root aifs-paper-data
```

The archive contains the saved five-fold partitions and prepared matrices. Use these slices directly; their normalization was computed before gene restriction.

### 2. Train one AIFS model

This command runs the recorded **Pancreas classification example, fold 0**:

```bash
aifs glm --data aifs-paper-data/prepared/pancreas/fold_0 \
  --output results/glm/aifs_pancreas_fold0 --task pancreas --fold 0 \
  --method aifs_l0 --backend sa --penalty 0.01539926526059492 \
  --seed 1852604614 --threads 1 --record-performance
```

Each training command uses **one method, one fold and one fixed parameter configuration**. Choose a separate output directory for each run.

### 3. Analyze the selected panel

```bash
aifs-example --scenario classification --run results/glm/aifs_pancreas_fold0 \
  --data aifs-paper-data/prepared/pancreas/fold_0 \
  --output analysis/classification --allow-network
```

`--allow-network` permits sending gene symbols and the candidate-gene background to g:Profiler. Expression matrices and cell metadata remain local.

**Preview without training:** regenerate the supplied example figures offline:

```bash
aifs-example --render-only --output examples/analysis/classification
```

| Worked example | Fold | Included analysis |
| :--- | :---: | :--- |
| CBMC regression | 3 | Training performance, panel size and enrichment |
| Pancreas classification | 0 | Training performance, panel size and enrichment |
| scRNA-to-MERFISH reconstruction | 3 | Training performance, taxonomy, Moran's I and neural-related enrichment |

See the [Example Guide](examples/README.txt) for all three training and analysis commands, and [Example Results](examples/RESULTS.txt) for the recorded metrics.

## Generalized-Linear Models

### Tasks

| Task | `--task` | Prediction | Training cohort | External cohort |
| :--- | :--- | :--- | :--- | :--- |
| CBMC | `cbmc` | Protein regression | CBMC | None |
| PBMC | `pbmc` | Protein regression | scProtein-curated CITE-seq PBMC | REAP-seq |
| Pancreas | `pancreas` | Cell-type classification | Baron | Muraro, Segerstolpe |
| Liver | `liver` | Cell-type classification | Aizarani | MacParland |
| Retina | `retina` | Cell-type classification | Menon | Lukowski |

Each task has five saved folds with 1,000 candidate genes per fold. To switch tasks, change `--task`, `--fold` and `--data` together.

### Methods and Parameters

| Method | `--method` | Tasks | Parameter to set |
| :--- | :--- | :--- | :--- |
| AIFS-L0 | `aifs_l0` | Regression, classification | `--penalty` |
| AIFS-Card | `aifs_card` | Regression, classification | `--target-k` and `--cardinality-strength` |
| Hard-concrete gates (HC) | `hc` | Regression, classification | `--penalty`; optionally `--learning-rate` |
| Lasso | `lasso` | Regression, classification | `--penalty` |
| Lasso with refitting | `lasso_refit` | Regression, classification | `--penalty` |
| Full-weight top-k refitting | `top_weight` | Regression, classification | `--target-k` |
| Minimum-redundancy maximum-relevance refitting (mRMR) | `mrmr` | Classification | `--target-k` |

For AIFS-Card, the gene count is optimized with a soft cardinality penalty. `--target-k` specifies the target, not an exact-size constraint:

```bash
aifs glm --data aifs-paper-data/prepared/pancreas/fold_0 \
  --output results/glm/aifs_card --task pancreas --fold 0 \
  --method aifs_card --target-k 10 --cardinality-strength 0.01
```

<details>
<summary>Copyable commands for all GLM baselines</summary>

These examples use Pancreas fold 0. Penalty values illustrate the single-run interface and can be changed.

```bash
aifs glm --data aifs-paper-data/prepared/pancreas/fold_0 \
  --output results/glm/hc --task pancreas --fold 0 --method hc --penalty 0.001

aifs glm --data aifs-paper-data/prepared/pancreas/fold_0 \
  --output results/glm/lasso --task pancreas --fold 0 --method lasso --penalty 0.001

aifs glm --data aifs-paper-data/prepared/pancreas/fold_0 \
  --output results/glm/lasso_refit --task pancreas --fold 0 --method lasso_refit --penalty 0.001

aifs glm --data aifs-paper-data/prepared/pancreas/fold_0 \
  --output results/glm/top_weight --task pancreas --fold 0 --method top_weight --target-k 10

aifs glm --data aifs-paper-data/prepared/pancreas/fold_0 \
  --output results/glm/mrmr --task pancreas --fold 0 --method mrmr --target-k 10
```

</details>

### Training Defaults

| Setting | Value / behavior |
| :--- | :--- |
| Continuous fitting | Ridge `alpha=1e-5`, mean-loss convention; unpenalized intercepts |
| AIFS initialization | Full-feature fit |
| AIFS checkpoint | Best training loss plus selection penalty |
| AIFS stopping | Patience 32; no outer iteration limit by default |
| SA | 32 reads, 200 temperature points, one sweep per point |
| Threads | `--threads 1` |
| HC | Adam, learning rate 0.01, batch size 512, patience 128 |
| Baseline refitting | Up to 512 continuous-fit iterations |
| Seed | Fixed benchmark seeds by task and fold at `--base-seed 0`; `--seed` overrides it |

<details>
<summary>Solver options, stopping rules and evaluation</summary>

- **Curvature:** AIFS-L0 with `--curvature full` uses SA by default. `diagonal` and `first_order` use an exact separable solver. AIFS-Card uses full curvature and full-precision SA.
- **Proposals:** AIFS can accept uphill proposals while keeping the best training-objective checkpoint. The current support initializes each GLM annealer call.
- **HC:** deterministic soft evaluation and exact nonzero-gate counting; the epoch-end stopping objective includes prediction loss, sparsity regularization, probability-weighted weight L2 and plain bias L2.
- **Seeds:** `--base-seed 0` uses the fixed five-fold benchmark seeds. Other base seeds use SHA-256 with namespace `aifs-sa`; CBMC and PBMC use the task identifiers `cbmc_seurat` and `pbmc_protein`. For exact replay of a recorded run, pass its effective seed through `--seed`. Effective seeds are saved with the run.
- **Run reuse:** `--resume` reuses a completed result only when configuration and data hashes match. An interrupted GLM fit restarts from its input.
- **Metrics:** internal regression uses R2; external regression uses mean target Pearson correlation. Classification uses macro-F1 and excludes external cells whose true labels are absent from training, while retaining all predicted classes.
- **Trajectories:** `--record-performance` records internal-test metrics at initialization and each iteration. The training objective still selects the checkpoint. Plots show actual selected gene count, not a scan of target budgets.

</details>

## Neural Reconstruction

### Run AIFS

Use the shared 1,122-gene scRNA/MERFISH data and [neural configuration](configs/neural.json):

```bash
aifs neural --config configs/neural.json \
  --data aifs-paper-data/prepared/neural/fold_3 \
  --output results/neural/aifs_fold3 --method aifs --fold 3 --backend sa --device cpu
```

Use `--device cuda` for GPU-based continuous training. The command pretrains the full-feature autoencoder and saves `initialization.pt`, then performs feature selection.

### Methods and Parameters

Neural parameters are scalar fields in `configs/neural.json`. A non-null `penalty` overrides the default for STG, ReconST or LassoNet.

| Method | `--method` | Main JSON setting | Default |
| :--- | :--- | :--- | :--- |
| AIFS-Card | `aifs` | `cardinality_penalty`, `target_k` | 0.001; 200 genes |
| Fractal Autoencoders (FAE) | `fae` | `fae_lambda1`, `fae_lambda2`, `target_k` | 4; 0.01; 200 genes |
| Stochastic gates (STG) | `stg` | Regularization coefficient lambda (`penalty`), `gate_learning_rate` | 0.00166666333333333; 0.01 |
| ReconST | `reconst` | `penalty` | 0.133333333333333 |
| LassoNet | `lassonet` | `penalty`, `lassonet_M` | 50; 10 |
| Highly variable genes (HVG) | `hvg` | `target_k` | 200 genes from the training-fold ranking |

<details>
<summary>Copyable commands for all neural baselines</summary>

After the AIFS command above, reuse its same-fold full-feature checkpoint. To pretrain each baseline independently, omit `--initialization`. Use `--device cuda` when available.

```bash
aifs neural --config configs/neural.json --data aifs-paper-data/prepared/neural/fold_3 \
  --output results/neural/fae --method fae --fold 3 \
  --initialization results/neural/aifs_fold3/initialization.pt

aifs neural --config configs/neural.json --data aifs-paper-data/prepared/neural/fold_3 \
  --output results/neural/stg --method stg --fold 3 \
  --initialization results/neural/aifs_fold3/initialization.pt

aifs neural --config configs/neural.json --data aifs-paper-data/prepared/neural/fold_3 \
  --output results/neural/reconst --method reconst --fold 3 \
  --initialization results/neural/aifs_fold3/initialization.pt

aifs neural --config configs/neural.json --data aifs-paper-data/prepared/neural/fold_3 \
  --output results/neural/lassonet --method lassonet --fold 3 \
  --initialization results/neural/aifs_fold3/initialization.pt

aifs neural --config configs/neural.json --data aifs-paper-data/prepared/neural/fold_3 \
  --output results/neural/hvg --method hvg --fold 3 \
  --initialization results/neural/aifs_fold3/initialization.pt
```

</details>

### Training Schedule

| Stage / setting | JSON field | Default |
| :--- | :--- | :--- |
| Shared autoencoder | `hidden`, `latent` | d-512-256-200-256-512-d |
| Activation / dropout | `dropout` | LeakyReLU(0.3); dropout 0.05 |
| Full-feature pretraining | `pretrain_epochs` | 1,800 epochs |
| AIFS alternating training | `rounds` | 50 rounds |
| Parameter updates per round | `theta_batches` | 48 minibatches |
| QUBO updates per round | `qubo_batches` | 48 sequential minibatches |
| Fixed-support training | `fixed_epochs` | 250 epochs |
| Baseline selection training | `baseline_epochs` | 300 epochs |
| Minibatch size | `batch_size` | 256 |
| Adam | `learning_rate`, `weight_decay` | 0.001; 0.00001 |
| Derivative EMA | `ema` | 0.95 |
| Support-change limit | `support_cap` | 3 per QUBO |
| SA budget | `reads`, `temperature_points` | 32 reads; 300 points, one sweep per point |
| Checkpoint cadence | `eval_every` | Every 10 rounds / epochs |
| CPU threads | `threads` | 1 |

<details>
<summary>Initialization, model selection and method-specific behavior</summary>

**Initialization and seeds.** `initialization.pt` contains weights from the end of all 1,800 pretraining epochs. A supplied initialization skips pretraining and must match the fold, training cells and feature order. Root seed 7, CV seed 20260714 and the fold determine the training seed, recorded in `request.json`. The prepared indices define the partitions.

**Model selection.** Validation R2 selects among eligible checkpoints within five genes of the trajectory's median gene count. Alternating rounds also record diagnostic validation metrics; eligible checkpoints remain every ten rounds/epochs. External MERFISH is evaluated after checkpoint selection. Neural R2 is calculated across all cells and genes.

**Methods.** AIFS freezes continuous parameters during QUBO updates while keeping dropout active. FAE shares an autoencoder between global and top-k weighted reconstruction. STG and ReconST use their selector-specific hard evaluation rules. LassoNet uses the upstream hierarchical proximal operator with SGD (learning rate 0.001, momentum 0.9, gradient clipping 5); other trainable selectors use Adam. HVG requires the saved training-only ranking.

</details>

### Full Precision and 14-bit SA

| Neural backend | Command option | QUBO preparation | Solver |
| :--- | :--- | :--- | :--- |
| Full precision | `--backend sa` | Original coefficients | CPU FastSA |
| 14-bit | `--backend split_sa` | Local precision adaptation and splitting | CPU FastSA |

The 14-bit recipe uses `quantization_mode="standard"`, `precision_search="legacy"` and `precision_size=1123`, including the auxiliary spin. Both modes use the bundled native solver.

<details>
<summary>Precision-adaptation details</summary>

Neural adaptation uses standard coefficient scaling and coarse/fine source-bit search. GLM CIM uses fixed 14-bit round adaptation with a 1,001-spin limit instead. Returned solutions are restored and ranked on the original QUBO.

The minimum-gap increment policy can require additional rounding when adjusted coefficients are off-grid; this is recorded in precision metadata. Exact split-energy equivalence applies to agreeing copies on that grid. Conflicting copies use majority-vote repair, also recorded in metadata.

</details>

## Analysis and Plots

| Command | Purpose | Input |
| :--- | :--- | :--- |
| `aifs-example` | Analyze one AIFS run, or redraw a supplied example | Completed run and data, or saved analysis tables |
| `aifs-bio` | Panel export, enrichment, taxonomy, Moran's I and spatial plots | Selected panels and biological data |
| `aifs plot` | GLM performance versus panel size | Completed GLM runs |
| `aifs-neural-report` | Neural benchmark and ablation summaries | Five matching folds per comparison group |

See the [Biological Analysis Guide](BIOLOGY_README.txt) for enrichment, taxonomy and spatial workflows.

<details>
<summary>GLM and neural comparison plots</summary>

```bash
aifs plot --results results/glm --output figures/glm
aifs plot --results results/glm --output figures/muraro --external muraro
aifs plot --results results/curvature --output figures/curvature --comparison curvature

aifs-neural-report --results results/neural_benchmark --comparison benchmark --output figures/neural
aifs-neural-report --results results/neural_curvature --comparison curvature --output figures/neural_curvature
aifs-neural-report --results results/neural_ema --comparison ema --output figures/ema
aifs-neural-report --results results/neural_cap --comparison cap --output figures/cap
```

| Comparison | Selection / aggregation rule |
| :--- | :--- |
| GLM benchmark | Nearest positive panel size per fold; training-score tie breaks; actual mean gene count and fold standard deviation |
| GLM curvature | SA-L0 with full, diagonal and first-order curvature |
| Neural benchmark / curvature | External MERFISH metrics from five distinct, matching folds |
| Neural EMA | Vary `ema` while holding `support_cap=3` |
| Neural support cap | Compare `support_cap=3` with `null`, holding `ema=0.95` |

GLM Lasso refit inherits Lasso selection. Check `selected_points.json` for fold coverage. Neural EMA/cap reports use validation metrics; cap reports also export training trajectories. Place only the intended comparison runs in each input directory. Incomplete runs, duplicate folds or mismatched settings produce a validation error.

</details>

## Reference

<details>
<summary>Input formats and preprocessing</summary>

| Workflow | Prepared input files |
| :--- | :--- |
| GLM | `x_train.npy`, `y_train.npy`, `x_test.npy`, `y_test.npy`, `feature_names.npy` |
| GLM external cohort | `external_<cohort>_x.npy`, `external_<cohort>_y.npy` |
| Neural | `x_train.npy`, `x_validation.npy`, `x_external.npy`, `feature_names.npy` |
| Neural HVG | Also needs `hvg_order.npy`: complete training-only ranking of feature indices |

All matrices share the same feature order and are loaded with `allow_pickle=False`. GLM regression targets have shape `(cells, outputs)`; classification labels are one-dimensional. Neural matrices are normalized float32 arrays. The companion archive also supports indexed arrays (`x.npy`, `y.npy`, `train.npy`, `test.npy`) and shared neural arrays; see the [Data Guide](DATA_README.txt).

For new raw inputs:

```bash
aifs prepare-glm --data raw_fold.npz --output prepared/pancreas/fold_0 --task classification
aifs prepare-neural --data neural_fold.npz --output prepared/neural/fold_0
```

**GLM NPZ:** `x`, `y`, `gene_names`, `train`, `test`, and optional `external_<cohort>_x/y`. Align transcript identifiers, protein targets and external label mappings before preprocessing. Remove zero-count cells at cohort QC and use unique candidate gene identifiers. PBMC targets must use the matched CLR representation.

**GLM preprocessing:** CP10K/log1p, training-only Seurat mean-binned dispersion HVGs, and training-derived feature z scores. Internal regression targets use training-derived scaling; external proteins retain their target representation for Pearson evaluation.

**Neural NPZ:** `scrna`, `merfish`, `gene_names`, `train`, `validation`. Inputs are aligned log2(1+count) matrices; preprocessing inverts the transform, independently applies CP10K/log1p and clips at 10. Use the saved partitions for the recorded examples.

</details>

<details>
<summary>Optional physical CIM</summary>

Physical CIM is available for full-curvature GLM AIFS-L0. The included client requires service authorization, project access and network connectivity. Set `KAIWU_PROJECT_NO` and, when initializing authorization, both `KAIWU_USER_ID` and `KAIWU_SDK_CODE` in your own shell. An already authorized runtime can omit the latter two.

```bash
aifs glm --data aifs-paper-data/prepared/pancreas/fold_0 \
  --output results/glm/aifs_cim --task pancreas --fold 0 \
  --method aifs_l0 --backend cim --penalty 0.001 --allow-cloud
```

CIM can consume service credits; `--allow-cloud` is required. Requests use 32 samples and fixed 14-bit round adaptation. Valid excess samples are retained. The client handles cloud-cache queries and bounded transport retries. See [Binary Runtime](BINARY_RUNTIME.txt) for the native components and authorization requirements.

</details>

### Outputs and Tests

| Output | Contents |
| :--- | :--- |
| Training directory | Model, selected support, evaluation, configuration/data hashes and training history |
| Analysis directory | Selected genes, enrichment response, numerical summaries and figures |
| `examples/` | Three AIFS single-fold records and their downstream results |

```bash
uv pip install --python .venv/bin/python -r requirements-dev.txt
python -m pytest -q
```

Tests use synthetic data. Native local-SA tests block network access; CIM-interface tests use test doubles and submit no jobs. Run tests after changing dependencies.

### Documentation and Attribution

| Guide | Contents |
| :--- | :--- |
| [Data](DATA_README.txt) | Prepared archive, integrity checks, input conventions and source citations |
| [Worked Examples](examples/README.txt) | Complete training-to-analysis commands and record descriptions |
| [Example Results](examples/RESULTS.txt) | Metrics for the three recorded AIFS runs |
| [Biological Analysis](BIOLOGY_README.txt) | Enrichment, taxonomy, Moran's I and spatial workflows |
| [Binary Runtime](BINARY_RUNTIME.txt) | Kaiwu components, platform requirements and offline verification |
| [Third-Party Notices](THIRD_PARTY_NOTICES.txt) | Method papers, upstream code, adapter descriptions and licenses |

Kaiwu binaries and the ReconST adapter are included with redistribution permission confirmed by the AIFS authors. Retain third-party notices and licenses when redistributing. Prepared expression matrices are distributed separately from the code.

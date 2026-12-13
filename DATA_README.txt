Companion public-data archive
=============================

Download the processed experimental data from Zenodo:
  https://doi.org/10.5281/zenodo.25151160

Frozen data reference: manuscript r168. Archive: aifs-paper-data-1.1.0.tar.gz.
The original multi-cohort inputs are large, so the archive contains the actual
experiment slices. It is about 320 MiB compressed and 3.5 GiB unpacked,
distributed separately from the code wheel.

Quick start
-----------
  tar -xzf aifs-paper-data-1.1.0.tar.gz
  aifs-bio verify-data --root aifs-paper-data
  aifs glm --data aifs-paper-data/prepared/pancreas/fold_0 \
    --output results/pancreas_l0 --task pancreas --fold 0 --method aifs_l0 --penalty 0.001
  aifs neural --config configs/neural.json \
    --data aifs-paper-data/prepared/neural/fold_0 --output results/neural --method aifs

No raw-data download or re-running HVG selection is required with this archive.
Every file has a SHA-256 and byte-size entry in DATA_SHA256.json. provenance.json
also records the source-array hashes, shapes, preprocessing and manuscript
reference. AIFS SA uses the bundled CPU FastSA runtime. Physical CIM requires
user-supplied service authorization and project access.
Baseline training uses the public dependencies listed in README.md.
The biology commands require no solver authorization and do not submit CIM jobs.

Generalized-linear tasks
------------------------
  prepared/cbmc/fold_0..4
  prepared/pbmc/fold_0..4
  prepared/pancreas/fold_0..4
  prepared/liver/fold_0..4
  prepared/retina/fold_0..4

All five saved folds per task are included, with 1,000 candidate genes per fold.
HVG sets may differ across folds. Each fold supplies x.npy/y.npy, train.npy,
test.npy and feature_names.npy. Saved normalization statistics and independent
external_<cohort>_x/y.npy are included where available. metadata.json contains target/class
names and evaluation-cohort information.

Training sources: human-only CBMC (8,003 cells), scProtein-curated PBMC (7,667), Baron
Pancreas (8,278), Aizarani Liver (10,184), Menon Retina (20,091).
External matrices include REAP-seq (PBMC), Muraro and Segerstolpe (Pancreas),
MacParland (Liver), Lukowski (Retina). Original label encodings are frozen;
unseen external labels are retained as unknown for the evaluation mask.

The processing recipe is alignment of the original gene identifiers, CP10K and
log1p on the original eligible/common-gene space, train-only classic Seurat
HVG ranking, and train-only feature z-scoring. Use the supplied 1,000-gene
slices directly: their normalization was computed before gene restriction. Regression
targets retain the original matched protein order and training-derived scaling;
PBMC targets start from the matched CLR representation. Saved indices are the
paper's actual partitions and should not be regenerated from a different RNG.

For alternate raw inputs, README.md documents prepare-glm. That entry point
requires aligned gene/target identifiers, cohort-level label mappings and explicit partitions. The supplied
exact slices are the complete reproducible inputs for this release.

Neural reconstruction
---------------------
This task uses the 1,122 genes shared by the scRNA and MERFISH matrices.
  prepared/neural/shared/x.npy               all 44,310 scRNA cells
  prepared/neural/shared/x_external.npy      all 215,278 external MERFISH cells
  prepared/neural/shared/feature_names.npy   stable gene IDs, original order
  prepared/neural/shared/gene_symbols.npy    corresponding gene symbols
  prepared/neural/fold_0..4/                 original train/validation indices

shared.json points to the common arrays using a relative path. The neural loader
uses the saved indices directly and preserves original sample order. The common
matrices are stored once rather than five times. Each fold also contains its
original hvg_order.npy for the HVG baseline. The model's feature-space IDs remain
the gene IDs, while biological annotations use the corresponding symbols.

The original log2(1+x) values were inverted in float32, restricted to the shared
genes, independently CP10K normalized with Scanpy, transformed with log1p and
clipped at 10. The exported arrays were generated with the original preprocessing
function and original five-fold manifest.

Biology data
------------
biology/neural contains the observed-expression matrix for 162,578 metadata-
matched MERFISH cells, gene IDs/symbols, public cell IDs, section labels, x/y/z
coordinates and class/subclass/supertype/cluster labels. Its rows are aligned to
the saved nearest-neighbor indices. This population is distinct from the full
external prediction population. Do not reorder one file independently.
Only public cell/taxonomy identifiers needed for analysis are included. Donor
genotype, sex and irrelevant metadata have been omitted.

The older companion archive also contains historical biology/glm panel tables
and reference gene statistics. The code package uses only the prepared inputs,
gene identifiers and spatial metadata from that archive. Export panels from
your own model outputs for the commands in BIOLOGY_README.txt. The code package
supplies only the three AIFS example panels and their individual analysis
responses, not historical multi-method result collections.

Public sources and reuse
------------------------
These are derived public research datasets, not datasets newly licensed by this
code release. Cite the source publications and observe their original terms:
  CBMC: Stoeckius et al.2017, GEO GSE100866
    https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE100866
  PBMC: Stoeckius et al.2017, GEO GSE100866; paired PBMC/REAP matrices
    curated for scProtein by Li, Hong, Li and Zhang (2025),
    "Benchmarking single-cell cross-omics imputation methods for surface
    protein expression," Genome Biology 26, 46.
    https://doi.org/10.1186/s13059-025-03514-9
    https://github.com/Zhangxf-ccnu/scProtein
    Data release: https://doi.org/10.5281/zenodo.12725699
  REAP-seq: Peterson et al.2017, GEO GSE100501
    https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE100501
  Pancreas: Baron et al.2016 / Muraro et al.2016 / Segerstolpe et al.2016
    GEO GSE84133 / GSE85241; ArrayExpress E-MTAB-5061
  Liver: Aizarani et al.2019 / MacParland et al.2018
    GEO GSE124395 / GSE115469
  Retina: Menon et al.2019 / Lukowski et al.2019
    GEO GSE137537; ArrayExpress E-MTAB-7316;
    Lukowski author release: https://zenodo.org/records/5515631
  scRNA/MERFISH: ReconST-distributed mouse-brain matrices and published taxonomy,
    Lu et al.2026: https://haoranlustat.github.io/ReconST/
    https://doi.org/10.1093/nar/gkag621
    The input matrices are Allen Brain Cell Atlas WMB-10Xv2-CTXsp scRNA
    (June 2023 release) and Zhuang-ABCA-4 MERFISH (August 2023 release).
    See the manuscript bibliography for the original atlas sources.

Hashes identify this frozen data snapshot and support verification of subsequent
downloads against these inputs.

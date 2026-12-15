# AMP–lncRNA

This repository accompanies the AMP–lncRNA manuscript. It contains the CNN and Transformer workflows, genome-wide screening outputs, the archived genomic and Ribo-seq analyses, model-interpretation code, and figure and table source data.

## Repository contents

| Directory | Contents |
|---|---|
| [00_environments](00_environments/) | Conda environments for model, lncRNA and Ribo-seq workflows |
| [01_models_and_benchmarks](01_models_and_benchmarks/) | Training, prediction, weights, feature workbook, data splits and holdout benchmark |
| [02_peptide_screening](02_peptide_screening/) | Window calibration, genome-wide scores, consensus pool and selected peptides |
| [03_model_interpretation](03_model_interpretation/) | UMAP, attention, amino-acid composition and novelty descriptors |
| [04_experimental_validation](04_experimental_validation/) | Experimental figure data and comparison with APEX |
| [05_genomics_and_riboseq](05_genomics_and_riboseq/) | Candidate mapping, GTEx, conservation and the Ribo-seq analysis behind Figs. 4–5 and Extended Data Fig. 2 |
| [06_molecular_dynamics](06_molecular_dynamics/) | Membrane geometry, RMSD/RMSF, snapshots and analysis scripts |
| [07_manuscript_figures](07_manuscript_figures/) | Six main figures, two Extended Data figures and 19 supplementary figures |
| [08_manuscript_tables](08_manuscript_tables/) | Extended Data Table 1, Supplementary Tables 1–11, Supplementary Data 1–3 and Source Data 1 |

Start with [data sources](DATA_SOURCES.md) for the inputs and releases and [reproduction notes](REPRODUCING.md) for commands and path settings.

### Model inference

Create the model environment with `conda env create -f 00_environments/predicted_model_DL.yml` and activate it with `conda activate predicted_model_DL`. The example uses the 50 synthesized sequences supplied in the repository, one sequence per line. Both models use the bundled six-column AAindex feature workbook from training. From the repository root, run:

```bash
python 01_models_and_benchmarks/transformer/predict.py \
  --input_file 02_peptide_screening/scores/selected_50_sequences.txt \
  --feature_path 01_models_and_benchmarks/features/aaindex6.xlsx \
  --output_dir runs/transformer_prediction

python 01_models_and_benchmarks/cnn/predict.py \
  --model_weights 01_models_and_benchmarks/cnn/best_model_weights.pth \
  --params_json 01_models_and_benchmarks/cnn/final_model_results.json \
  --aa_index_path 01_models_and_benchmarks/features/aaindex6.xlsx \
  --input_file 02_peptide_screening/scores/selected_50_sequences.txt \
  --output_dir runs/cnn_prediction
```

For a different checkpoint, pass its path explicitly and use the corresponding feature definition and model parameters. For training, the model scripts accept explicit train, validation and test paths. Pass the split appropriate to the analysis you are reproducing. The test results in Supplementary Table 1 correspond to the original manuscript holdout. That split can contain homologous sequences across partitions.

### Screening output

The [consensus pool](02_peptide_screening/scores/consensus_gt_0.999.csv) contains 32,410 sequences with both genome-wide scores strictly greater than 0.999. The [selected 50 sequences](02_peptide_screening/scores/selected_50_sequences.txt) are available as a plain-text list. Exact sequence matches to the [CNN output](02_peptide_screening/scores/cnn_scores.csv) and the [Transformer output](02_peptide_screening/scores/transformer_scores.csv) provide the two probabilities for each selected peptide. All 50 are present once in each prediction file and both probabilities exceed 0.999. The same values appear in the [selected-peptide score file](02_peptide_screening/scores/selected_peptide_scores.csv) and [Supplementary Data 1](08_manuscript_tables/Supplementary_Data_1_tested_peptides.xlsx). The three holdout thresholds are documented in [Supplementary Table 1](08_manuscript_tables/Supplementary_Table_1_holdout_performance.xlsx).

### Experimental figure data

`04_experimental_validation/` contains the datasets used for the experimental figures. See the manuscript Methods for experimental procedures.

| Directory | Data |
|---|---|
| `01_mic/` | MIC values for the 50 candidates and controls (Fig. 3b) |
| `02_hemolysis/` | Haemolysis (Fig. 3e) |
| `03_cytotoxicity/` | 293T and RAW264.7 cytotoxicity, and the strain-level selectivity table (Fig. 3c and Supplementary Fig. 8) |
| `04_serum_stability/` | Serum stability (Fig. 3d) |
| `05_serial_passage/` | Serial-passage MIC data (Fig. 6g and Supplementary Fig. 19) |
| `06_circular_dichroism/` | Circular dichroism spectra (Supplementary Fig. 15) |
| `07_sem/` | Scanning electron micrographs of *K. pneumoniae* treated with peptide 13-3. [Fig. 6c](07_manuscript_figures/Fig06.png) and [Supplementary Fig. 16](07_manuscript_figures/Supplementary_Figure_16_electron_microscopy.png). |
| `08_apex_comparison/` | APEX predictions, the experimental comparison workbook, and Fig. 3a plot data |

[Supplementary Data 3](08_manuscript_tables/Supplementary_Data_3_apex_comparison.xlsx) contains the 50-candidate APEX comparison and the complete per-strain predictions for those candidates. The [assembled Fig. 3](07_manuscript_figures/Fig03.png) includes the APEX comparison and strain-level selectivity. The [Fig. 3a data](04_experimental_validation/08_apex_comparison/figure_3a_data.csv) and [Fig. 3c data](04_experimental_validation/03_cytotoxicity/figure_3c_selectivity.tsv) accompany the panels.

The [assembled Fig. 2](07_manuscript_figures/Fig02.png) shows the fixed target intervals in the original ORFs and the measured recovery by window and stride. [Supplementary Fig. 7](07_manuscript_figures/Supplementary_Figure_07_novelty_and_confidence.png) uses the lower of the two genome-wide probabilities for the confidence panel.

### Citation and licensing

Please cite the accompanying manuscript and the third-party data sources when using this repository. The authors will add the manuscript citation and project license at release. Each external resource is subject to its own terms.

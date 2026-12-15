# Reproducing the analysis

## Paths

Run the commands from the repository root, or call the scripts by absolute path. Fixed repository inputs use paths derived from the script location. User-supplied paths may be absolute or relative to the directory from which the command is run. Choose external paths for large inputs and a separate output path for a new run.

| Setting | Value and default |
|---|---|
| Model input switches | `--input_file` for prediction, plus the feature table, weights and parameter switches shown in the README |
| Model training switches | `--train_data`, `--valid_data`, `--test_data`, `--aa_index_path`; both final-training scripts and CNN tuning use `--output_dir`, and Transformer tuning uses `--output-dir` |
| `AMP_LNCRNA_RIBOSEQ_DIR` | Directory with a `bam/` subdirectory. Defaults to `05_genomics_and_riboseq/04_riboseq/` inside this repository |
| `AMP_LNCRNA_REFERENCE_DIR` | Directory with the v47 GTF, transcript FASTA and primary assembly FASTA plus index. Defaults to the `ref/` subdirectory of the configured Ribo-seq directory |
| `AMP_LNCRNA_SAMPLE_SHEET` | Optional TSV with the same columns as `05_genomics_and_riboseq/04_riboseq/samples.tsv`. Absolute BAM paths work directly; relative BAM paths are relative to the Ribo-seq directory |
| `AMP_LNCRNA_PSITE_OFFSETS` | Optional TSV. The repository includes the Jurkat offset table at `05_genomics_and_riboseq/04_riboseq/inputs/psite_offsets_Gawron_Jurkat.tsv` |
| `AMP_LNCRNA_TWOBIT_DIR` | Optional directory containing UCSC 2bit files for conservation |
| `AMP_LNCRNA_MD_DIR` | Parent directory of system folders such as `13_3/gromacs/`, `134/gromacs/`, `139/gromacs/` and `13_14/gromacs/`. The RMSD/RMSF workflow also references the 13-3 index under `13_3_80/gromacs/`. See the filenames in the configuration section of each MD script |
| `AMP_LNCRNA_FIG67_OUTPUT`, `AMP_LNCRNA_SUPPLEMENT_OUTPUT` | Output directories for the archived Ribo-seq and supplementary plotting scripts. Both default under `runs/` |

## Analysis examples

Run in the appropriate environment. The three bundled sequence splits and AAindex workbook are the default training inputs. The environment YAML files are versioned recipes for the three tasks; see [data sources](DATA_SOURCES.md) for historical reference tools.

```bash
conda env create -f 00_environments/Riboseq_analysis.yml
conda activate Riboseq_analysis
export AMP_LNCRNA_RIBOSEQ_DIR=/path/to/riboseq_data
export AMP_LNCRNA_REFERENCE_DIR=/path/to/grch38_reference

python 05_genomics_and_riboseq/01_locate_candidate_peptides.py \
  --peptide-csv 02_peptide_screening/scores/selected_50_sequences.txt \
  --output-dir runs/mapping

python 05_genomics_and_riboseq/02_build_locus_tables.py \
  --matches runs/mapping/peptide_genomic_matches_50.tsv --output-dir runs/mapping
```

The main Ribo-seq and conservation workflows write results to their module's `outputs/` directories. Use a working copy of the repository before replacing archived outputs. The Ribo-seq plotting script generates source panels for Fig. 5 and Extended Data Fig. 2 from the included result tables. It reads the v47 GTF and indexed Jurkat CHX and LTM BAMs for the locus tracks. The supplementary plotting script generates Supplementary Figs. 9–14 from the included result tables.

```bash
python 05_genomics_and_riboseq/04_riboseq/figures_6_7_source_data/build_fig6_7.py
python 05_genomics_and_riboseq/supplementary_figure_scripts/build_supplementary_figures.py
```

For the benchmark, use `python 01_models_and_benchmarks/benchmark/score_holdout.py --help` to select weights, test data and output. The two plotting and evaluation scripts in the same directory take `--predictions` to select a scored CSV. The bundled [holdout scores](01_models_and_benchmarks/benchmark/holdout_scores.csv) can be passed to both scripts to reproduce the summaries without running inference. Candidate thresholds in the benchmark evaluate labelled test data. The genome-wide screening pool uses strict greater-than on both scores.

## Script inputs and outputs

| Step | Inputs | Outputs |
|---|---|---|
| CNN and Transformer tuning | In each model directory, `train.py` reads three whitespace-delimited sequence/label splits and the AAindex workbook. The feature loader reads the amino-acid letter from `Name` and six numeric descriptors in workbook column order. BLOSUM62 is defined in code. | Search results and checkpoints in `runs/cnn_training/` or `runs/transformer_training/` by default. The release contains the inference checkpoints in the respective model directories. |
| Final training histories (Extended Data Fig. 1a,b) | Each model's `train_final.py` uses the same input formats with fixed hyperparameters. | The generated `training_results.json` contains `step_losses`. The archived histories are [CNN](01_models_and_benchmarks/cnn/training_history.json) and [Transformer](01_models_and_benchmarks/transformer/training_history.json). |
| Inference and holdout (Fig. 1b, Supplementary Fig. 2) | See the two commands in the README. For holdout scoring, `score_holdout.py` needs the labelled test split and feature table. It reads the two bundled weights and CNN parameters by default. | CNN writes `predictions.csv`. Transformer writes a CSV named from the input stem. The benchmark writes `runs/benchmark/test_predictions.csv`. Pass this CSV to `evaluate_consensus.py` and `plot_thresholds.py`. |
| Embeddings and attention (Fig. 1c–g) | [CNN UMAP](03_model_interpretation/cnn_umap.py), [Transformer UMAP](03_model_interpretation/transformer_umap.py) and [attention](03_model_interpretation/transformer_attention.py) take `--model_weights`, `--predictions_csv` and `--aa_index`. Use the matching model's score CSV. UMAP also takes `--known_amps` and, for the manuscript comparison, `--known_non`. | Figures in `--output_dir`. The attention script also exports its summary. The exact reference sequence sets and sampled UMAP coordinates are external to this package. |
| Genome-wide screen (Fig. 2c) | [CNN scores](02_peptide_screening/scores/cnn_scores.csv) use `Sequence, Probability`. [Transformer scores](02_peptide_screening/scores/transformer_scores.csv) use `sequence, probability_positive`. The sequence column of either file provides the corresponding model inputs, one peptide per record. | Join on sequence and retain both scores strictly greater than 0.999. The saved consensus table uses `sequence, tf_prob, cnn_prob, cnn_class`. The selected 50 have a separate CSV keyed by peptide ID and sequence, with probabilities copied from the two source prediction tables. |
| Locus, expression and conservation (Fig. 4) | Mapping reads the selected sequence list and the GENCODE v47 references. Supply your transcript FASTA with `--transcript-fasta` if the filename differs. GTEx uses the two bundled files under `05_genomics_and_riboseq/02_gtex_expression/inputs/`. Conservation also needs UCSC chains, target assemblies and the hg38 phyloP service. | Mapping and locus outputs go to `--output-dir`. The chromosome, GTEx and conservation scripts write their respective module outputs. |
| Ribo-seq (Fig. 5 and Extended Data Fig. 2) | Five indexed BAMs listed in the [sample sheet](05_genomics_and_riboseq/04_riboseq/samples.tsv), reference annotation, genome and offsets. Mapping of predicted peptides consumes the saved ORF sequences and threshold-specific consensus files from step 08. | Numbered steps under `05_genomics_and_riboseq/04_riboseq/outputs/`. The numbered scripts cover QC, P-sites, periodicity, sequence export and mapping. Step 08 model scoring/threshold joins are supplied as result tables. |
| APEX and selectivity (Fig. 3a,c) | Fig. 3a data are in [the APEX CSV](04_experimental_validation/08_apex_comparison/figure_3a_data.csv). Fig. 3c data are in [the selectivity TSV](04_experimental_validation/03_cytotoxicity/figure_3c_selectivity.tsv), which uses MIC and CC50 from Supplementary Data 1 and Supplementary Table 2. | [Assembled Fig. 3](07_manuscript_figures/Fig03.png). |
| Molecular dynamics (Fig. 6d–f and Supplementary Figs. 17–18) | The two scripts in `06_molecular_dynamics/` read GROMACS simulation files under `AMP_LNCRNA_MD_DIR`. See each script's system/replicate configuration. | New geometry, RMSD/RMSF and snapshot files under `runs/`. The repository includes the XVG series and 48 PDB snapshots used for downstream inspection. The [simulation file index](06_molecular_dynamics/README.md) maps the available files to the panels and lists the external production data. |

## Window and stride calibration (Fig. 2b,e)

The [calibration table](02_peptide_screening/window_calibration/results/interval_recovery.csv) compares 25 settings on the same 100 target intervals (seed 42). AMP lengths define the intervals. The fragment sequences come from the original ORFs. In the archived run, the 6,492 distinct fragments in the mapping table match the 6,492 scored sequences. Use exact-sequence deduplication to reproduce this calibration. The genome-wide CD-HIT step is separate. With the archived scores, the highest interval recovery is 57/100 for a 13-residue window and stride 1. A positive fragment scores at least 0.5 and the union must cover at least 80% of the interval.

To recalculate the table or panels from the saved scores in a new output directory, run from the repository root in the model environment:

```bash
mkdir -p runs/calibration
cp 02_peptide_screening/window_calibration/results/fragment_intervals.tsv 02_peptide_screening/window_calibration/results/target_intervals.json runs/calibration/
python 02_peptide_screening/window_calibration/calibrate_windows.py analyze --scores 02_peptide_screening/window_calibration/fragment_scores.csv --outdir runs/calibration
```

Preparing the fragments from scratch also needs the 100 DRAMP records and the ordered ORF FASTA supplied to that run. The `prepare` subcommand accepts `--amp`, `--orf`, `--outdir` and `--dedup exact`. AMP Scanner v2 supplies the fragment probabilities. The legacy JSON field `insert_pos` denotes the start of the target interval.

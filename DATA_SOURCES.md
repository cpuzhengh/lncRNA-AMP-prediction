# Data sources

| Resource | Version or accession |
|---|---|
| Human transcript and genome references | [GENCODE human release 47](https://www.gencodegenes.org/human/release_47.html), GRCh38.p14. Use the v47 GTF, lncRNA transcript FASTA and primary assembly genome FASTA with its `.fai` index |
| GTEx gene median TPM | [GTEx Portal v11](https://gtexportal.org/home/datasets/), 2025-08-22, RNASeQC 2.4.3, GENCODE v47. The included CSV archive corresponds to `GTEx_Analysis_2025-08-22_v11_RNASeQCv2.4.3_gene_median_tpm.gct.gz` |
| Cross-species references | [UCSC hg38 liftOver chains](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/liftOver/) for panTro6, rheMac10, canFam6, bosTau9, mm39, galGal6 and danRer11, plus [hg38 phyloP100way](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/phyloP100way/) |
| Ribo-seq reads | [GSE74279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE74279) (SRR2732970, SRR2733100), [GSE208041](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE208041) (SRR20106168) and [GSE158930](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE158930) (SRR15324714, SRR15324723). The manuscript analysis used separate archived GRCh38 BAMs aligned with STAR 2.7.11b |
| Model features and training sequences | [AAindex1 release 9.2](https://www.genome.jp/aaindex/aaindex_help.html), February 2017, and BLOSUM62. The manuscript cites APD3, DRAMP and DBAASP for positives and UniProt Swiss-Prot for negatives. The repository contains the feature workbook, three labelled splits and holdout scores. The exact upstream sequence database snapshots were not recorded in the release |
| Genome-wide CNN and Transformer outputs | Project prediction tables for 1,385,793 sequences. The selected-peptide file copies the positive probabilities from the CNN column \`Probability\` and the Transformer column \`probability_positive\` by exact sequence. |
| Screening calibration predictor | [AMP Scanner v2](https://github.com/dan-veltri/amp-scanner-v2), February 2020 model release as recorded in the calibration script |
| Comparison predictor | [APEX](https://www.nature.com/articles/s41551-024-01201-x), Wan et al., 2024. The included APEX output is the 50-row subset of the archived run matched by sequence |
| Simulation files | GROMACS 2023.3 as reported in the manuscript. This package includes analysis tables and selected snapshots. The production trajectories, run inputs and topologies are external. A deposit identifier has yet to be supplied |

GitHub holds processed tables and code. Obtain raw reads and references from their upstream sources. The BAM paths and settings in the sample sheet refer to the aligned inputs used for the reported results. Remapping the original reads requires the corresponding preprocessing and STAR settings.

The `lncRNA` environment recipe covers CPAT and CD-HIT. CPC2, PLEK and EMBOSS transeq also appear in the manuscript workflow. The repository starts its genome-wide screening record at the saved fragment scores and does not supply the original end-to-end invocation or the exact upstream database snapshots. The APEX citation identifies the publication. The exact checkout and model snapshot used for the saved prediction file remain to be confirmed.

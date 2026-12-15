# Molecular dynamics

| Files | Manuscript use |
|---|---|
| [membrane_geometry](membrane_geometry/) | Four systems with the peptide centre-of-mass height, terminus heights and tilt series. The peptide height and tilt support Fig. 6e,f. |
| [snapshots](snapshots/) | 48 PDB snapshots, including four time points (0, 100, 250 and 400 ns) for each of three replicates per system. Used for Fig. 6d and Supplementary Fig. 17. |
| [rmsd_rmsf](rmsd_rmsf/) | 24 XVG series covering RMSD and RMSF for the four systems and three replicates. Used for Supplementary Fig. 18. |
| [Geometry analysis](analyze_membrane_geometry.py) and [structural stability analysis](analyze_structural_stability.py) | GROMACS commands and input filenames for the analysis of the trajectories. |

The archived geometry traces span 0–500 ns. The snapshots contain the peptide and membrane coordinates used for rendering. To regenerate these series from the simulations, provide the production trajectories and run files specified by the scripts (\`.xtc\`, \`.tpr\`, \`.ndx\` and, where required, \`.gro\`). A deposit intended to support full reproduction should also include the initial and final configurations, topologies and simulation parameter files. See the [reproduction guide](../REPRODUCING.md) for the input directory setting.

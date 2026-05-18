# What is Love? Semantic Change in Love-Related Words in Song Lyrics

This repository contains the code, results, and report materials of our project for the course 20879 - Language Technology, taught by Professor Dirk Hovy at Bocconi University.

Authors: Mattia Arecco, Daniele Bacci, Claudia Brambilla, Pietro Maran, Rebecca Rinero (Bocconi University).

Final paper: [What is Love](What_is_Love.pdf).

## Abstract

Love is a central theme of popular music, but
it is unclear whether its linguistic meaning
changes over time. To explore this question, we
analyze the evolution of love-related language
in English song lyrics, investigating whether
its semantic associations change across time
and genres. Standard diachronic embedding
methods compare word meanings by measuring how far aligned word vectors move across
time. However, in song lyrics, genre imbalance, slang, repetition, and changing corpus
size can make distance-based movement difficult to interpret. We address this point by combining diachronic word embeddings with interpretable semantic axes1
, allowing us to study
not only whether love-related words move, but
also which semantic associations they move to.
Our analysis shows that the semantic field of
love does not follow a single uniform trajectory,
but rather genre-dependent patterns. These findings suggest that song lyrics can be used to
study semantic change, but that broad concepts
such as love require directional semantic interpretation and robustness checks.

## Repository structure

```text
.
├── data/
│   └── genius-lyrics-cleaned/
│       └── README.md              # Placeholder for the cleaned lyrics dataset; raw data are not included.
│
├── src/                           # Project source code.
│   ├── phase1/                    # Corpus preparation, SGNS training, alignment, and displacement scripts.
│   ├── phase2/                    # Semantic-axis preparation and analysis scripts.
│   └── *.py                       # Plotting, auditing, and comparison utilities.
│
├── slurm/                         # HPC/SLURM job scripts used to run the pipeline.
│   ├── phase1/                    # Jobs for preprocessing, training, alignment, and displacement.
│   ├── phase2/                    # Jobs for semantic-axis preparation and scoring.
│   └── analysis/                  # Jobs for audits, summaries, and plotting.
│
├── results/                       # Lightweight outputs kept for reproducibility and inspection.
│   ├── ablation_comparison/       # Aggregated CSVs comparing controls and robustness checks.
│   ├── ablation_inputs/           # Selected semantic-axis outputs used to build ablation summaries.
│   ├── audits/                    # Word-count, anchor-coverage, and candidate-selection audits.
│   ├── figures/                   # Final figures used in the presentation/report.
│   ├── phase1/                    # Phase 1 summaries and metadata; trained embeddings are excluded.
│   └── phase2/                    # Semantic-axis configs, summaries, and selected plots.
│
├── 20879_project_pitch_group4.pdf # Initial project pitch.
├── In_class_presentation.pdf      # Class presentation.
├── What_is_Love.pdf               # Final report
└── .gitignore                     # Excludes raw data, trained models, embeddings, logs, and large artifacts.

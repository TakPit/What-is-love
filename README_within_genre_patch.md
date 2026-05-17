# Within-genre full-size ablation patch

Copy this package into the `Project` folder.

## Replace existing file

- `src/phase1/corpus_preparation_and_exploration.py`

This patched version lets `--genre-keep` filter the corpus even when `--balance-mode none`, which is required for full-size one-genre runs.

## Add new files

- `results/phase2/semantic_axes_preparation/semantic_axes_config4.json`
- `local_scripts/run_within_genre_phase1.ps1`
- `local_scripts/run_within_genre_phase2.ps1`
- `local_scripts/inspect_within_genre_phase1.ps1`
- `local_scripts/inspect_within_genre_phase2.ps1`

## Run order

From the `Project` folder, activate your own Python environment first. Then run:

```powershell
.\local_scripts\run_within_genre_phase1.ps1
.\local_scripts\inspect_within_genre_phase1.ps1
.\local_scripts\run_within_genre_phase2.ps1
.\local_scripts\inspect_within_genre_phase2.ps1
```

Default genres are `pop`, `rock`, and `rb`. Default bins are 1970s through 2010s.

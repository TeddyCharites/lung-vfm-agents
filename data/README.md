# Data

All data lives in `DATA_DIR` (default `~/datasets`, inside WSL), never in the repository and never
under `/mnt/*`. Scripts refuse a `DATA_DIR` under `/mnt/`. Run every download inside `tmux`.
Nothing here is committed except the small case lists in `configs/splits/`.

| Set | Use | Script | Download | Peak disk |
|---|---|---|---|---|
| LUNA16 subset0 (~89 cases) | **Sanity check of the RetinaNet pipeline only. Never for evaluation** (the bundle was trained on LUNA16) | `download_luna16.sh` | ~6 GB (estimate: 1/10 of ~60 GB; the script prints the real size) | ~12 GB |
| LIDC-IDRI, 95 cases outside LUNA16 | TN1 | see `lidc_subset.md` | printed by `download_lidc.py --dry-run` | = download |
| CT-RATE validation, 200 cases | TN2 | `download_ct_rate.py` | **Not downloaded in W1-3**, only the case list (`configs/splits/ct_rate_val.json`). Images are 42.2 GB (measured), fetched in W2-2 | ~5 GB with batches of 20 |
| OSIC, 30 candidate patients | TN3 (20 will be used) | `download_osic.sh` | the Kaggle zip is large (unknown until downloaded; the script wants 30 GB free) | zip + subset, printed at the end |

WSL disk: about 940 GB free at the time of writing.

## Accounts you need

- Hugging Face: accept the CT-RATE terms and run `huggingface-cli login` once (the scripts read the
  cached token; nothing goes into `.env`).
- Kaggle: token in `~/.kaggle/access_token` (scripts only check the file exists) and accept the OSIC competition rules.
- Python extras for the scripts: `uv sync --extra data`.

## Order of commands

```bash
bash data/download_luna16.sh --dry-run && bash data/download_luna16.sh
uv run python data/download_ct_rate.py --dry-run     # list only, writes configs/splits/ct_rate_val.json
# CT-RATE images: W2-2, in batches of 20: download -> run CT-CLIP -> save results -> delete images
bash data/download_osic.sh 30
# LIDC: the four steps in lidc_subset.md (needs LUNA16 first)
uv run python scripts/qc_overlay.py --limit 5        # PNGs in $DATA_DIR/qc, check the yellow circles
```

## Notes

- **CT-RATE** uses the `valid_fixed` folder (v2: HU already corrected). One volume per patient,
  brain scans removed, balanced over nodule x fibrosis (50 each). Labels are predicted from reports
  by a classifier, not read by radiologists. `--batch-size/--batch/--no-keep/--run-cmd` download a
  batch, run a command on it and delete it. License CC BY-NC-SA 4.0: do not redistribute, cite
  Hamamci et al.
- **OSIC**: only the CSVs and the chosen patients are extracted from the zip (slice thickness at most
  2.5 mm, at least 100 slices, seed 0); list in `configs/splits/osic_candidates.json`.
  These 30 are chosen before any HU check: after preprocessing, cases with `hu_suspect=true` in
  `meta.json` (some OSIC scans are shifted by about -1000 HU) are excluded from every experiment.
  Count them with `python -m lungvfm.preprocess.summary <preprocess output dir>`.
  Result on the 30 candidates (2026-12-17, `preprocess.run` at commit `88dc592`, lungmask 0.2.22):
  29 processed, 1 error (duplicate slice positions, two images per position), 2 `hu_suspect`
  (excluded), **27 clean for TN3**; 5 of the 27 have `lobe_lung_mismatch`, leaving 22 for analyses
  that need lobes; 0 lobe timeouts.
- **LUNA16 URLs** (Zenodo record 3723295) could not be checked from the development sandbox; the
  script tests them before downloading and stops with a clear message if they changed.
- `qc_overlay.py` draws the annotation circle; lobe masks are overlaid when W1-2 has produced them.

## LIDC outlines for TN1

`data/lidc_dump_annotations.py` writes the radiologists' outlines of the 95 TN1 series from
pylidc's database to `$DATA_DIR/lidc/annotations/` (isolated environment, command in the file).

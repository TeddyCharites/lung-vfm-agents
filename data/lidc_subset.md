# LIDC-IDRI subset for TN1 (outside LUNA16)

Goal: 95 (all eligible) LIDC-IDRI cases that LUNA16 did not use, because the RetinaNet bundle was trained on
LUNA16 (rule 5). Exclusion is **by patient**, not only by series. No NBIA Data Retriever is needed:
`tcia_utils` downloads by SeriesInstanceUID. Run everything inside tmux.

```bash
# 0. LUNA16 files first (the 888 series come from candidates_V2.csv)
bash data/download_luna16.sh

# 1. Nodule table from pylidc's built-in database (isolated env: pylidc breaks with NumPy 2). ~3 min.
uv run --no-project --python 3.11 --with pylidc --with "numpy<1.24" --with "scipy<1.12" \
   --with "matplotlib<3.8" --with "pandas<2.1" --with "setuptools<81" \
   python data/lidc_dump_nodules.py --out "$DATA_DIR/lidc/nodule_table.csv"

# 2. Choose the cases and split by patient (seed 0): writes configs/splits/lidc_tn1.json
uv run python data/select_lidc_subset.py --n-val 30 --max-cases 130

# 3. Download (dry-run prints the total GB first)
uv run python data/download_lidc.py --dry-run
uv run python data/download_lidc.py
```

Selection rule: a nodule counts when at least 3 of the 4 radiologists outlined it and the mean
diameter is at least 3 mm (`n_annotators >= 3`, `mean_diameter_mm >= 3`, from pylidc). The number of
cases that really qualify is printed by step 2 and written to the JSON; it can be below 130. Report
that number in the TN1 results, do not assume 130.

LIDC-IDRI: CC BY 3.0, cite Armato et al. 2011 and the TCIA paper (Clark et al. 2013).
Limitation: LUNA16 dropped scans with thick slices, so this remainder skews to thick-slice cases.

# Data Access — SUPPORT2

Unlike every earlier notebook in this series, SUPPORT2 needs **no Kaggle
attachment at all** by default — `fetch_ucirepo(id=880)` pulls it
directly from the UCI Machine Learning Repository over the open internet,
which Kaggle notebooks have by default. If a session has internet
disabled, `CFG.kaggle_fallback_dir` is checked for a manually-attached
Kaggle mirror (search "SUPPORT2" under Add Input → Datasets) as a second
option before falling back to synthetic data.

## Repo-ingest note: documented vs. actual behavior

The paragraph above is copied verbatim from the source notebook's Sec. 2.
It does **not** match what the notebook's code actually does:

- `src/data/support2_loader.py::load_support2_kaggle` is the only
  implemented, called loader. It reads exclusively from a hardcoded
  Kaggle directory (`SUPPORT2_KAGGLE_DIR`, matching `CFG.kaggle_fallback_dir`)
  and raises if that directory or a CSV under it isn't found.
- `fetch_ucirepo` (the documented primary, no-credentialing path) is
  imported in the notebook's environment cell but never called anywhere.
  A stub, `fetch_support2_ucirepo`, is included in `support2_loader.py`
  for shape parity with this document, but it raises `NotImplementedError`
  — it was not implemented in the source notebook and nothing here
  invents that logic.
- There is no synthetic-data fallback path exercised in practice:
  `make_synthetic_support2` exists but the loader's caller intentionally
  re-raises on failure instead of falling back to it (see the comment in
  the source notebook: "Synthetic fallback is DISABLED intentionally.").

**To actually run this pipeline today**, attach the Kaggle dataset
"SUPPORT2" (search under Add Input → Datasets; e.g.
`margaritakholostova/support-ii-dataset-with-critically-ill-patients`)
at `SUPPORT2_KAGGLE_DIR`, or point `CFG.kaggle_fallback_dir` at wherever
you've placed a SUPPORT2 CSV locally. No account or data use agreement is
required for the dataset itself. Wiring up the documented `fetch_ucirepo`
path is open work — see the note above `fetch_support2_ucirepo` in
`support2_loader.py`.

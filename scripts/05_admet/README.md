# ADMET analysis scripts

The retained ADME pipeline accepts the released validity cohort and the
complete unique-SMILES prediction table:

```bash
python scripts/05_admet/admet_ai_adme_pipeline.py \
  --mode plot \
  --input data/05_admet/adme/molecule_validity_cohort.csv.gz \
  --predictions data/05_admet/adme/unique_smiles_predictions.csv.gz \
  --outdir result/05_admet/adme_recomputed
```

Use `--mode predict` or `--mode all` only in an environment containing
ADMET-AI and its model assets. The retained environment record is
[`config/05_admet/retained_environment.txt`](../../config/05_admet/retained_environment.txt).

`incremental_admet_ai_adme_reuse.py` can inventory compatible external
predictions and infer only missing canonical SMILES. Its external search root
is intentionally supplied on the command line.

The toxicity notebook contains the retained harmonization, target balancing,
statistics, and plotting logic. Final result tables are included, but a full
replay of its discovery/harmonization stages requires the external per-workflow
ADMET-AI toxicity tables arranged beneath the documented `external_inputs`
locator.

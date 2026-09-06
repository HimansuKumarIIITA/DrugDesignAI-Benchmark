# SAFC backend identities

Two BRAF/3SKC SAFC backends are intentionally available. Their inputs,
artifacts, scores, and scientific status are not interchangeable.

| Backend ID | Representation | Target head | Result status | Score field |
|---|---|---|---|---|
| `engineered_extra_trees_v1` | Historical engineered 128-D complex vectors, averaged over 50 conformations | 75-model ExtraTrees ensemble | Retained historical analysis | `safc_extra_trees_score` |
| `equiscore_tl_v1` | Official frozen EquiScore graph encoder and ligand-pooled 128-D representation, averaged over 50 conformations | Repeated scaffold-CV `128 -> 64 -> 32 -> 1` DNN | Smoke validated; results not yet recomputed | `safc_equiscore_tl_score` |

The first backend is the source of the currently published repository tables,
metrics, rankings, and figures. Its feature builder is not the EquiScore graph
encoder, so those outputs must be called engineered-feature ExtraTrees results.
They remain available as a historical or sensitivity-analysis backend.

The second backend pins official EquiScore revision
`8b2a9289cf7d181fa49de6ac6712260e8c500c4a`, verifies an official checkpoint,
runs the upstream graph construction and model, freezes the backbone, and
captures the 128-D input to the official task MLP. It uses the retained BRAF
binary labels directly and has no pActivity cutoff. ProLIF 1.0.0 is fixed from
the immutable `15a13585...` revision of the public
`TeletcheaLab/CADD-EquiScore` fork, whose two checkpoint bytes match this
adapter; later ProLIF defaults are not silently substituted.

The new backend uses a monotonic result-status contract:

```text
implementation_only -> smoke_validated -> cv_recomputed
                    -> candidate_scoring_recomputed -> paper_result
```

Only `paper_result` may be cited as the result used in a revised manuscript or
replacement figure. Advancing to that status is a deliberate release decision;
the code does not do so automatically. The implementation was added after
bioRxiv v1, and future true EquiScore-TL results must be described as a
post-v1 recomputation.

The 1,117 generated candidates have all 55,850 external docking poses. The
128,500 training poses were not retained, so they must be regenerated before
the true EquiScore-TL head can be trained. Historical serialized arrays are not
accepted as a substitute. See
`scripts/06_safc/equiscore_tl/README.md` for the executable contract.

Smoke validation covered both pinned official checkpoints on upstream sample
data and a complete 50-conformation extraction/aggregation for one retained
BRAF candidate. The real ensemble retained one successfully parsed and
topology-valid but unfavorable zero-contact pose and still aggregated exactly
50 embeddings. It did not train the BRAF head or produce a candidate score.

# SAFC data

The [post-v1 analysis](../../doc/safc_post_v1.md) reads the retained BRAF
labels but does not reuse historical engineered arrays as graph embeddings.
Fixed predictions for statistical replay are [separate](../../result/06_safc/post_v1/input/).

`model_development/` contains target-specific BRAF labels, compressed docking
and graph indexes, provenance configuration, and the selected ExtraTrees
artifact. `braf_application/` contains the BRAF/3SKC candidate input,
2FB8/1UWH/3SKC receptor ensemble, and generated-candidate features.
`md_mmgbsa_followup/` records the availability boundary for future
trajectory work.

Large raw objects remain external; see
`../../doc/external_large_file_manifest.tsv`.

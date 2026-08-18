# Public Release Checklist

- Choose and add a license for this harness.
- Pin all 12 upstream repositories to tested commits/tags.
- Publish checksums and official download links for weights without redistributing restricted files.
- Remove `config.json`, outputs, structures, checkpoints, catalogs, credentials, and user paths.
- Run `python scripts/validate_portable_paths.py` and require a zero exit code.
- Run `python -m compileall src scripts helpers` and the test suite.
- Run `smd-benchmark validate` on a clean installation.
- End-to-end smoke one target for all 12 methods.
- Verify restart behavior and separate resource logs.
- Report method-specific conditioning and molecule-count semantics in the paper.
- Preserve invalid/raw generations when the upstream representation allows it.


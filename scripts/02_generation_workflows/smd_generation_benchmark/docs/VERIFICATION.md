# Verification status

All 12 harness identifiers are registered, have an output artifact contract,
and are exercised by a repository test that builds their target-local command
and configuration without importing the upstream project. Config and manifest
relative-path resolution are also tested.

| Verification layer | Status |
|---|---|
| 12-method registry | passed |
| Example-config coverage | passed for all 12 methods |
| Adapter command construction | passed for all 12 methods |
| Output artifact-pattern coverage | passed for all 12 methods |
| Relative config/manifest paths | passed |
| Native upstream execution | requires external repositories, environments, weights, and native inputs |

Static contract coverage detects missing registrations, malformed command
construction, absent output patterns, and path-wiring regressions. It does not
claim that an audit-time upstream HEAD accepts every historical command or
that the retained paper outputs were reproduced. Native one-target smoke runs
belong in the missing-data/external-execution list until those resources are
provided.

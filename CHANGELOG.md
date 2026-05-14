# Changelog

## 2026-04-01 - Phase-1 + Phase-2 experiment summary

### Scope
- Added and validated the end-to-end comparison flow for:
  - G0: single-candidate baseline
  - G1: best-of-4 candidate selection (Phase-1)
  - G2: best-of-4 with repair loop (Phase-2)
- Produced deterministic E2E experiment artifacts and comparison reports.

### Key metrics
- Phase-1 speedup gain: +30% (speedup_mean: 1.000 -> 1.300).
- Phase-2 compile pass-rate gain: +50% (compile_pass_rate: 0.6667 -> 1.0000).
- Phase-2 correctness pass-rate gain: +50% (correctness_pass_rate: 0.3333 -> 0.6667).

### Notes
- Improvements were measured on a strict same-task-set G0/G1/G2 E2E setup.
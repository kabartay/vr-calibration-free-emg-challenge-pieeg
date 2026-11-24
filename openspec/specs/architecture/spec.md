# architecture Specification

## Purpose
TBD - created by archiving change establish-baseline-pipeline. Update Purpose after archive.

## Requirements

### Requirement: Layered package
The package `aura` SHALL consist of the layers `domain`, `application`, `adapters` and `interfaces`, each importing only itself and inner layers; `domain` and `application` SHALL import only the standard library and numpy.

#### Scenario: Layer test
- **WHEN** `.venv/bin/python -m pytest tests/test_architecture.py` runs
- **THEN** it passes, and fails if for example `aura/domain` imports pandas

### Requirement: torch and LightGBM in separate processes
No module SHALL import both torch and LightGBM; model presets SHALL import their adapter only when built.

#### Scenario: CNN and LightGBM presets in one CLI
- **WHEN** `python -m aura cv --model lgbm` runs
- **THEN** torch is never imported and the process does not crash

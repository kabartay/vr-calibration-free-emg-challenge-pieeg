# OpenSpec

Context and rules: `config.yaml`. The experiment log with every number stays in `docs/DESIGN.md`.

## Layout

- `specs/<capability>/spec.md`: what the pipeline does now. Capabilities: `architecture`, `windowing`,
  `validation`, `submission`.
- `changes/<slug>/`: work intended or in progress (`proposal.md`, `tasks.md`, optional `design.md`,
  `specs/` deltas).
- `changes/archive/<date>-<slug>/`: finished changes. Rejected changes start their proposal title with
  `REJECTED:`, keep the measured numbers in `tasks.md` and are archived with `--skip-specs`.

## Workflow

1. Proposal (Why / What Changes / Non-goals / Falsified by / Cost) and a spec delta if behaviour changes:
   `openspec new change <slug>`.
2. Tasks, each with the command that verifies it; tick one only with the measured result next to it.
3. Results into `docs/DESIGN.md` (and `docs/ARCHITECTURE.md` if layers or ports change).
4. `openspec validate <slug> --strict`, then `openspec archive <slug> -y` (or `--skip-specs`).

## Count open tasks

```
cat openspec/changes/*/tasks.md 2>/dev/null | grep -c "^- \[ \]"
```

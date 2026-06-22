# JSON Sidecar and Baseline (Repo Summary)

Source: workspace `analysis_docs/38_json_sidecar_and_polybench_baseline.md`

## Enable JSON Sidecar

```text
-streamhls-dump-polyhedral-info='format=json compute-deps dump-dataflow-graph dump-partition-opportunities dump-hls-prep-plan'
```

Write JSON to a file without changing human default:

```text
-streamhls-dump-polyhedral-info='... sidecar-output=/tmp/kernel.json'
```

## Stable Top-Level Blocks

```text
schema_version: 1
tool: streamhls-polyhedral-sidepath
polyhedral_scop_summary
dependence_summary
pdfg_summary
fifo_summary
reduction_summary
partition_summary
hls_prep_summary
unsupported_summary
diagnostic_status
```

Legacy detailed sections (`statements`, `access_instances`, `polyhedral_dataflow_graph`, etc.) remain available.

## Baseline Script

```bash
./scripts/run_polyhedral_sidepath_baseline.sh synthetic
./scripts/run_polyhedral_sidepath_baseline.sh selected
./scripts/run_polyhedral_sidepath_baseline.sh all
```

Default output directory:

```text
/tmp/streamhls_polyhedral_sidepath_baseline
```

Generates:

```text
json/*.json
summary.csv
summary.md
```

Default pipeline and HLS C emit unchanged.

Round 13: PDFG edges may include `distance.source=text_fallback` (schema v1
compatible). See `polyhedral_core_audit.md`.

# Polyhedral Statement Model Design (Repo Summary)

Source: workspace `analysis_docs/28_polyhedral_statement_model_design.md`

## Core Point

Polyhedral work centers on:

```text
statement / domain / access / schedule
```

Access-centric dump was bootstrap only. Grouped statements are required now.

## Chosen Model

```text
groupingMode = write-rooted-with-fallback
```

| Kind | Meaning |
| --- | --- |
| `WriteRooted` | one stmt per store + preceding loads in same block |
| `AffineBlock` | remaining unassigned accesses in a block |
| `AccessCentric` | final fallback |

## Statement Fields

```text
stmt-id, name, kind, anchor, rootOp, block, loopBand,
domainText, scheduleText, lexicalOrder, accessIds
```

Schedule MVP:

```text
loop-band(%iv0, %iv1, ...; lexical=N)
```

## Access Invariants

```text
statement domain != access effective domain
```

Uses:

- `getOpIndexSet` for domain text;
- `MemRefAccess::getAccessRelation` for relation text;
- `GuardKind::AffineIf` for guarded accesses.

## Validation Snapshot

| Case | statement_count | write_rooted | access_centric |
| --- | ---: | ---: | ---: |
| simple affine | 1 | 1 | 0 |
| two stores | 2 | 2 | 0 |
| gesummv | 3 | 2 | 1 |
| gemm | 3 | 2 | 1 |

ISL smoke (option on): `{ [i] : 0 <= i <= 3 }`

ISL relations and real `isl_union_*` maps supported for simple/symbol/guarded cases.

Shared-load: per-statement read instances; diagnostic lists all instance ids.

Validation: use `mlir/input/*.mlir` + prep pipeline — see `validation_pipeline.md`.

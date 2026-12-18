# Manual market-data intake

The Data Engineer resolves each required dataset in this order:

1. Read the checksum-verified market archive.
2. Reuse a structurally validated operator-supplied CSV, when present.
3. For an uncovered series only, call the corresponding live data API if its credential is configured.
4. If no source can provide the series, return a blocked DATA_GATE with exact resource requests. The Streamlit app stops the remaining agents and opens the data-intake dialog.

This prevents live API use when the archive already covers the series. When a series is missing from the archive and no upload exists, only that series may trigger a live request.

## Accepted CSV inputs

Upload or paste UTF-8 CSV. Files must contain a header row and at least one data row.

| Identifier | Required columns | Meaning |
|---|---|---|
| `DFII10` | `date,value` | FRED 10-year real Treasury yield |
| `DGS10` | `date,value` | FRED 10-year Treasury yield |
| `DGS2` | `date,value` | FRED 2-year Treasury yield |
| `T10YIE` | `date,value` | FRED 10-year breakeven inflation |
| `XAU_USD` | `datetime,open,high,low,close` | Daily XAU/USD OHLC; optional extra columns such as volume are retained |

Dates must parse, be unique, and values must be numeric. Gold prices must be positive and satisfy basic OHLC high/low consistency. Rows are sorted chronologically during intake. Structural checks do not establish source authenticity, accuracy, licensing, or market freshness.

## Provenance and use

The sidecar manifest records a SHA-256 digest, row count, observation dates, source class `USER_PROVIDED`, and the structural checks performed. The Data Engineer and later agents receive the dataset ID, local artifact path, and provenance through the checkpoint handoff. The full CSV remains an input artifact for deterministic calculations; raw observations are not copied into LLM prompts.

The user's upload is treated as an authorized analytical input, but is never relabeled as FRED/Twelve Data verified or independently validated. Reports should distinguish it from `VERIFIED_ARCHIVE` and `LIVE_API`. A checksum only detects later file changes; it does not validate the truth of the values.

If the DATA_GATE is blocked, the app deliberately does not resume downstream agents on the old run after its inputs change. Upload the requested files and start a new checkpointed run so every agent and deterministic analysis sees the same input snapshot. Streamlit Community Cloud's local filesystem is ephemeral; keep original CSVs securely and upload them again if the app loses its local artifacts.

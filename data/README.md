# Data policy

The repository does not contain the authors' original transaction data.
The training fallback is synthetic and is marked in generated metadata as
`data_provenance=synthetic_calibrated_proxy`.

If the authors' data become available, place a local copy under `data/raw/`
and pass it through the data-loading option. Do not commit private or
licensed data to Git. Document the filename-independent schema, license, and
SHA256 in a separate local or archival record.

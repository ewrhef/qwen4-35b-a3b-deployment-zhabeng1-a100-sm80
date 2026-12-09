# IMPLEMENTATION MATRIX

One row per stronger-AI requirement. A requirement is not complete until its expected and actual sha256 match and its evidence command is recorded.

| ID | Raw requirement (exact excerpt) | Target file / byte range | Expected sha256 | Actual sha256 | Status | Evidence command |
|---|---|---|---|---|---|---|
| R-001 |  |  |  |  | pending |  |

## Rules for this table

- No row may be marked `done` without a matching sha256.
- No row may be silently dropped.
- If a requirement spans multiple files, split it into sub-rows.
- If a requirement changes an existing file, record both the before and after hash.
- Binary files must be compared with `cmp` and hashed with `sha256sum`.
- The final report must include all rows and all mismatches.

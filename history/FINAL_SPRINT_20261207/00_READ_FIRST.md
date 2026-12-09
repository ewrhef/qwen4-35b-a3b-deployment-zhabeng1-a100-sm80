# FINAL SPRINT — READ FIRST AFTER ANY CONTEXT COMPRESSION

This folder is the external memory for the final sprint. If the conversation has been summarized, compressed, or resumed, read this file before doing anything else.

## User's hard rules

1. Follow the stronger AI's guidance exactly. Every required implementation must be present. No deletions, no merging, no substitutions, no unrequested "optimizations".
2. Byte-for-byte alignment: code, parameters, file tree, paths, binaries, and configs must match the guidance. Record a sha256 for every changed file and compare with the expected hash.
3. If the guidance conflicts with the current implementation, the guidance wins. Do not assume the current code is correct; the user has explicitly said the current code has many bugs.
4. If a requirement is ambiguous or impossible to implement byte-for-byte, stop and report the exact ambiguity. Do not guess.
5. Do not switch devices and do not open a browser for this task. The task must stay on the cloud VM. Do not restart production, QAPI, or SGLang before the guidance is received.
6. The raw guidance is the source of truth, not a summary of it.

## Required workflow when the stronger AI guidance arrives

1. Save the **raw** guidance verbatim into `01_STRONG_AI_GUIDANCE_RAW.md`. Do not translate, rewrite, or summarize it.
2. Compute `sha256sum 01_STRONG_AI_GUIDANCE_RAW.md` and append it to `03_STATE_SNAPSHOT.md`.
3. Build `02_IMPLEMENTATION_MATRIX.md`: one row per requirement, with requirement ID, raw requirement excerpt, target file/byte, expected sha256, actual sha256, status, evidence command.
4. Execute only rows in the matrix. Do not batch unrelated changes. After each row, update the matrix and append a checkpoint to `03_STATE_SNAPSHOT.md`.
5. At the end, run a full manifest verification and report every missing or mismatched row. Never claim success while a row is unverified.

## Context-loss recovery protocol

- Read this file first.
- Then read `03_STATE_SNAPSHOT.md` for the latest known state and paths.
- Then read `02_IMPLEMENTATION_MATRIX.md` for the current checklist.
- Verify the filesystem and running processes before trusting any remembered status.
- Do not rely on a compressed summary for file contents, hashes, or production state.

## Current phase

Stronger AI guidance has **not** been received yet. Current production state is frozen. Do not start implementation until the raw guidance is saved and hashed.

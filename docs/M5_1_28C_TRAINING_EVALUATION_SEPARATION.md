# M5.1.28-C — Training/evaluation separation guard

## Change

`genesis_model.independent_benchmark` accepts the training manifest used by the candidate model. It validates the manifest with the project's existing `load_dataset_manifest` contract, then rejects every benchmark input that shares one of the following with a manifest record:

1. resolved file path;
2. exact raw SHA-256;
3. SHA-256 after the project's canonical text preprocessing.

The report binds the training-manifest SHA-256 and emits `training_separation.status = passed` only after all supplied evaluation files pass. The command-line interface requires `--training-manifest`. Report comparison rejects missing/unverified separation evidence and refuses to compare runs made against different training manifests.

## Verification

- Focused benchmark tests: 10 passed.
- Full selected test suite: 96 passed, 0 failed.
- `python -m compileall -q genesis_model tests`: passed.
- CLI help confirms the mandatory `--training-manifest` option; a 12-case CLI smoke with a temporary random checkpoint and manifest passed, including 389 held-out perplexity tokens.

## Limitations

This only blocks exact-document reuse. It does not detect paraphrases, semantic overlap, benchmark examples embedded in larger documents, or content leaked through a different transformed representation. Independent corpus-level contamination analysis remains necessary. The current bundle has no production manifest, so all manifest checks in this cycle use synthetic test fixtures.

## Training impact

No training was run. No optimizer steps, weight changes, production checkpoints or real model benchmark results were created.

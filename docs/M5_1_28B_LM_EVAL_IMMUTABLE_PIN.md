# M5.1.28-B — External lm-evaluation-harness Runtime Preflight

## Upstream lock

- Repository: `https://github.com/EleutherAI/lm-evaluation-harness`
- Immutable commit: `9da15d3c8b63e9558c30623c84eded26d27d6fb2`
- Upstream version at commit: `0.4.14.dev0`
- Repository licence: MIT
- GENESIS optional extra: `lm-eval @ git+https://github.com/EleutherAI/lm-evaluation-harness.git@9da15d3c8b63e9558c30623c84eded26d27d6fb2`

At this pinned revision, `lm_eval.api.registry.get_model()` calls `load_plugins("lm_eval.models", model_registry)`. Model entry points are materialized lazily; the registry supports the plugin's `@register_model("genesis-native")` decorator upgrading its matching entry-point placeholder. The pinned `LM` base declares `loglikelihood`, `loglikelihood_rolling` and `generate_until` as abstract methods; the GENESIS adapter implements all three.

## Implementation

- Changed optional evaluation dependency from mutable Git `main` to the immutable full commit SHA.
- Bumped GENESIS package version from `0.1.1` to `0.1.2`.
- Added `genesis_model/lm_eval_preflight.py`.
- Preflight checks installed `lm-eval` version, installed `lm_eval.models` entry point, exact entry-point target, real `get_model("genesis-native")` resolution, subclass relationship to `lm_eval.api.model.LM`, and required abstract methods.
- Exit codes: `0` passed, `2` blocked because the harness is absent, `1` integration failure.
- Added six tests for successful contract simulation, missing harness, wrong entry-point target, registry failure and incomplete interface.

## Verification

- Targeted preflight tests: 6 passed.
- Real preflight in this environment: `blocked` because `lm-eval` is not installed.
- `git ls-remote` and `pip index versions lm-eval` both failed with DNS resolution errors for external hosts.
- The test shim validates the preflight logic only; it is not represented as the external harness runtime.
- No external benchmark task ran and no model weights were loaded or changed.

## Remaining gate

Install the pinned optional extra in a disposable environment with approved package-host access, then run `python -m genesis_model.lm_eval_preflight`. Only a `passed` report constitutes actual plugin discovery evidence. After that, run a small local task with a retained approved GENESIS checkpoint. Production evaluation remains blocked until such a checkpoint and a governed evaluation corpus are available.

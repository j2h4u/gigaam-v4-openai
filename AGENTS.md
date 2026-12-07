# Development checks

Run `just gate-full` before merging. It checks the lockfile, formatting,
lint, strict types, import contracts, module boundaries, workflow and
supply-chain policy, dead code, clones, packaging, CRAP, dependencies,
offline integration and container startup. Run focused checks during edits.

Fix findings in code. Keep the suppression budget at zero and preserve the
independent Radon limits of CC 10 and CRAP 30 per production function.
Keep tests offline, except the container smoke test, which downloads the
pinned model on a cold cache. Mutation testing is outside the current gates.

The HTTP adapter composes the application and its audio/recognition adapters.
Keep dependency directions executable in `tach.toml` and the import contracts.
See the [development commands](README.md#проверки-перед-изменениями).

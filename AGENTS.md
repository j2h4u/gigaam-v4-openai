# Development checks

Run `just gate-full` before merging. It checks the lockfile, formatting,
lint, strict types, import contracts, module boundaries, workflow and
supply-chain policy, dead code, clones, packaging, CRAP, dependencies,
offline integration and container startup. Run focused checks during edits.

Fix findings in code. Keep the suppression budget at zero and preserve the
independent Radon limits of CC 10 and CRAP 30 per production function.
Keep tests offline, except the container smoke test, which downloads the
pinned model on a cold cache. The Hypothesis stateful models of admission
and reservation run in the gates; keep them derandomized, without an example
database, so every run checks the same sequences. Mutation testing is outside
the current gates.

The HTTP adapter composes the application and its audio/recognition adapters.
Keep dependency directions and public import interfaces executable in
`tach.toml`, alongside the named import-linter contracts. Fix clone findings
or review a specific pair before recording an acceptance. Run extended design
reports on demand, outside the required gates.
See the [development commands](README.md#проверки-перед-изменениями).

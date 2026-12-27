# bloodtok

## Design principles

- KISS. Choose the simplest design that meets the current requirements for correctness and performance.
- AHA. Avoid hasty abstractions. Allow small duplications until the shared behavior is clear and extracting it makes the code easier to change.
- YAGNI. Add features, configuration options and extension points only when a current use case needs them.

## API design before the first stable release

Design the API for current use cases. Change or remove public APIs and ABI symbols freely when that simplifies the design.

Update all affected callers, bindings, examples and tests in the same change. Remove obsolete entry points. Do not keep aliases, wrappers, fallback paths or deprecation notices for backward compatibility. Document only the current API. Skip migration guides and old-to-new comparisons.

Keep the reference tests for tiktoken and Hugging Face. They check tokenization correctness independently of bloodtok's API.

## Language boundaries & testing

- Keep the core library (`src/`) strictly zero-dependency (Blood `std` only), native benchmarks, and tests in Blood. Keep the Python binding package under `python/` and external-baseline benchmark harnesses under `bench/`.
- Keep all core logic in Blood (tokenization, special-token allow/disallow checks, parallel batch encoding/decoding, model-to-encoding resolution, official vocab metadata/SHA-256 verification, and file loading). Keep `python/bloodtok/` as a minimal `ctypes` wrapper: library discovery, Python↔C type marshaling, exception mapping, lifecycle management, and HTTPS file download (`urllib.request`) only because Blood `std` has no built-in TLS/HTTPS client. Do not duplicate regexes, special-token scanning, thread pools, model tables, or SHA-256 verification in Python.
- Prefer differential reference testing against tiktoken and Hugging Face (`tests/` verified by `bench/rust/src/bin/reference.rs`) and official Unicode conformance suites (`NormalizationTest.txt`, `DerivedGeneralCategory.txt`) through `src/test.blood`.
- Do not add permanent unit tests for private implementation details; use temporary diagnostic tests when investigating failures and add regression inputs to the reference fixtures when new discrepancies are discovered.
- Keep dedicated tests only for guarantees that reference implementations cannot verify (memory budgets, malformed vocabularies, unknown token IDs, interface contracts).
- Never modify expected reference results to accommodate an optimization.

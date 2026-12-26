# Pulse

## Design principles

- KISS. Choose the simplest design that meets the current requirements for correctness and performance.
- AHA. Avoid hasty abstractions. Allow small duplications until the shared behavior is clear and extracting it makes the code easier to change.
- YAGNI. Add features, configuration options and extension points only when a current use case needs them.

## API design before the first stable release

Design the API for current use cases. Change or remove public APIs and ABI symbols freely when that simplifies the design.

Update all affected callers, bindings, examples and tests in the same change. Remove obsolete entry points. Do not keep aliases, wrappers, fallback paths or deprecation notices for backward compatibility. Document only the current API. Skip migration guides and old-to-new comparisons.

Keep the reference tests for tiktoken and Hugging Face. They check tokenization correctness independently of Pulse's API.

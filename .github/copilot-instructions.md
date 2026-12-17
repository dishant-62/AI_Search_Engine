- [x] Verify project instructions exist.
- [x] Clarify requirements: Python 3.11, local ingestion and search only; no cloud or paid APIs.
- [ ] Scaffold the project.
- [ ] Implement modular ingestion components.
- [ ] Verify required Python extensions and environment.
- [ ] Install dependencies and run tests.
- [ ] Create and run a test task.
- [ ] Validate ingestion and similarity search.
- [ ] Complete architecture and function documentation.

## Project conventions
- Keep loaders, cleaning, chunking, embeddings, storage, and orchestration separate.
- Use explicit provider interfaces for future Azure adapters, not Azure SDK dependencies.
- Never log document bodies or full vectors by default. Inspection is explicitly opt-in.
- Use deterministic IDs, model-tokenizer token counts, and offline unit-test doubles.
- Preserve source attribution when deduplicating identical documents.
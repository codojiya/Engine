# Creator Engine: rules for every agent

Offline, local video enhancement for content creators. Windows desktop only.
Read docs/BUILD_PROMPT.md before any work. For UI work also read docs/DESIGN_PROMPT.md and docs/DESIGN.md.

## Hard rules
- Project files, venvs, node_modules, models, caches and temp files live in E:\CreatorEngine. Set cache variables (PIP_CACHE_DIR, npm cache, HF_HOME, TORCH_HOME, CARGO_HOME, RUSTUP_HOME, TEMP, TMP) for the project.
- Ask before installing system software, changing global settings, or deleting anything you did not create.
- Never modify or overwrite source videos.
- No cloud APIs, telemetry or paid services in the product.
- Minimum GPU is RTX 2050 4 GB. Development GPU is RTX 3050 6 GB. One GPU job at a time.
- Check the licence of every dependency and model weight; record it in docs/LICENSES.md.
- Never claim something works without running it. Paste the command and its real output in the report.
- Never fake results: no placeholder processing presented as real, no invented benchmarks, no skipped or weakened tests to get a pass.
- If blocked or unsure about a requirement, stop and ask.

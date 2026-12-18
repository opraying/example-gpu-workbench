# example-gpu-workbench

Standalone example repository (`opraying/example-gpu-workbench`), migrated from `holt` `apps/gpu-workbench`.
Standalone example under `mbt-examples/` (paired with `boom/holt`, `boom/studio`, and `example-design-studio`); build and release independently.

- Consume only public SDKs (`opraying/verx`, `verx/effect` for MoonBit; `verx` / `@verx/*` / `@holt/*` published/linked packages for TS). Never import `opraying/holt/*` internals.
- Check before committing: `bun install`, then `../../boom/holt/toolchain/scripts/verx build . --platform macos`.
- Temp files go in `scratchpad/` (gitignored); never commit `node_modules/`, `_build/`, `.build/`, `.mooncakes/` or `dist/`.
- Version lives in this repo (`moon.mod`/`package.json` + `holt.jsonc`); tag releases here, not in `holt`.

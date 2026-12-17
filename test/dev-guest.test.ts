// gpu-workbench's guest compile must keep the `"use gpu"` → `__TYPEGPU_META__`
// rewrite in the emitted JS via `verx build`.

import { spawnSync } from "node:child_process";
import { describe, expect, it } from "@effect/vitest";
import { existsSync, readFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { checkoutRoot } from "../../../boom/holt/scripts/paths/checkout-root.ts";

const appDir = fileURLToPath(new URL("..", import.meta.url));
const root = checkoutRoot();
const outDir = join(appDir, ".build/out/test-macos");
const guestJs = join(outDir, "gpu-workbench-main.js");

const appFragment = (bundle: string): string => {
  const match = bundle.match(/async function startTypeGpu(?:\$\d+)?\(region\b/);
  expect(match?.index ?? -1).toBeGreaterThan(-1);
  const start = match!.index!;
  const at = bundle.indexOf("const fragment =", start);
  expect(at).toBeGreaterThan(-1);
  return bundle.slice(at, at + 600);
};

describe("gpu-workbench guest build", () => {
  it("keeps TypeGPU meta in the compiled bundle", () => {
    rmSync(guestJs, { force: true });
    const res = spawnSync(
      join(root, "toolchain/scripts/verx"),
      ["build", appDir, "--platform", "macos", "--outdir", outDir, "--json"],
      { cwd: root, encoding: "utf8", env: { ...process.env, HOLT_SKIP_HERMES: "1" } },
    );
    expect(res.status, res.stderr || res.stdout).toBe(0);
    expect(existsSync(guestJs)).toBe(true);
    const fragment = appFragment(readFileSync(guestJs, "utf8"));
    expect(fragment).toContain("__TYPEGPU_META__");
    expect(fragment).toContain("ast:");
  }, 300_000);
});

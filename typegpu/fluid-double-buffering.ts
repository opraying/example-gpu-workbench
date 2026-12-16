// Fluid (double buffering), from `simulation/fluid-double-buffering`.
//
// The docs keep a fixed 256² grid of velocity (xy) and density (z), not a
// canvas-sized field, so there is nothing to scale down. Two storage buffers
// swap each frame. One guarded dispatch reads one and writes the other — a
// single step, not the docs' 64-step catch-up. The source and the four
// obstacles stay at the control defaults (a drip near the top, a box, side
// walls, and a floor); nothing tracks a pointer. The fragment colors that
// grid the same way and covers the region. Early returns are flattened so
// each one is the last statement of its block.

import { randf } from "@typegpu/noise";
import tgpu, { d, std, type TgpuMutable, type TgpuReadonly } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface FluidDoubleBufferingProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "fluid";
  dispose(): void;
}

const GRID_SIZE = 256;
const CELL_COUNT = GRID_SIZE * GRID_SIZE;
const MAX_OBSTACLES = 4;

type GridData = typeof GridData;
/**
 * x - velocity.x
 * y - velocity.y
 * z - density
 * w - unused
 */
const GridData = d.arrayOf(d.vec4f, CELL_COUNT);

const BoxObstacle = d.struct({
  center: d.vec2i,
  size: d.vec2i,
  enabled: d.u32,
});
const BoxObstacleArray = d.arrayOf(BoxObstacle, MAX_OBSTACLES);

const SourceParams = d.struct({
  center: d.vec2f,
  radius: d.f32,
  intensity: d.f32,
});

const inputGridSlot = tgpu.slot<TgpuReadonly<GridData> | TgpuMutable<GridData>>();
const outputGridSlot = tgpu.slot<TgpuMutable<GridData>>();

/** Docs defaults: box, left wall, right wall, floor. Normalized, then snapped to the grid. */
const obstaclesCpu = [
  { x: 0.5, y: 0.2, width: 0.2, height: 0.2, enabled: true },
  { x: 0, y: 0.5, width: 0.1, height: 1, enabled: true },
  { x: 1, y: 0.5, width: 0.1, height: 1, enabled: true },
  { x: 0.5, y: 0, width: 1, height: 0.1, enabled: true },
];

const isValidCoord = (x: number, y: number): boolean => {
  "use gpu";
  return x < GRID_SIZE && x >= 0 && y < GRID_SIZE && y >= 0;
};

const coordsToIndex = (x: number, y: number) => {
  "use gpu";
  return x + y * GRID_SIZE;
};

const getCell = (x: number, y: number): d.v4f => {
  "use gpu";
  // Out-of-range loads on a storage buffer are zero. Skip the load.
  let value = d.vec4f();
  if (isValidCoord(x, y)) {
    value = d.vec4f(inputGridSlot.$[coordsToIndex(x, y)]);
  }
  return value;
};

export async function startFluidDoubleBuffering(
  region: GpuRegion,
): Promise<FluidDoubleBufferingProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const gridAlphaBuffer = root.createBuffer(GridData).$usage("storage");
  const gridBetaBuffer = root.createBuffer(GridData).$usage("storage");
  const obstacles = root.createReadonly(
    BoxObstacleArray,
    obstaclesCpu.map(({ x, y, width, height, enabled }) => ({
      center: d.vec2i(Math.round(x * GRID_SIZE), Math.round(y * GRID_SIZE)),
      size: d.vec2i(Math.round(width * GRID_SIZE), Math.round(height * GRID_SIZE)),
      enabled: enabled ? 1 : 0,
    })),
  );
  const time = root.createUniform(d.f32, 0);
  const sourceParams = root.createUniform(SourceParams, {
    center: d.vec2f(0.5, 0.9),
    radius: 0.01,
    intensity: 0.1,
  });

  const isInsideObstacle = (x: number, y: number): boolean => {
    "use gpu";
    let inside = false;
    for (const obs of obstacles.$) {
      if (obs.enabled !== 0) {
        const minX = std.max(0, obs.center.x - d.i32(obs.size.x / 2));
        const maxX = std.min(GRID_SIZE, obs.center.x + d.i32(obs.size.x / 2));
        const minY = std.max(0, obs.center.y - d.i32(obs.size.y / 2));
        const maxY = std.min(GRID_SIZE, obs.center.y + d.i32(obs.size.y / 2));
        if (x >= minX && x <= maxX && y >= minY && y <= maxY) {
          inside = true;
        }
      }
    }
    return inside;
  };

  const isValidFlowOut = (x: number, y: number): boolean => {
    "use gpu";
    return isValidCoord(x, y) && !isInsideObstacle(x, y);
  };

  const computeVelocity = (x: number, y: number): d.v2f => {
    "use gpu";
    const gravityCost = 0.5;
    const cell = getCell(x, y);
    let leastCost = cell.z;

    // Slot 0 starts as "stay". A strictly cheaper neighbor replaces it and
    // resets the count; ties append. Five slots cover the stay plus four
    // neighbors (the docs' array is one short when every neighbor ties).
    const dirChoices = [d.vec2f(0, 0), d.vec2f(0, 0), d.vec2f(0, 0), d.vec2f(0, 0), d.vec2f(0, 0)];
    let dirChoiceCount = 1;

    const neighborOffsets = [d.vec2i(0, 1), d.vec2i(0, -1), d.vec2i(1, 0), d.vec2i(-1, 0)];
    for (const offset of tgpu.unroll(neighborOffsets)) {
      const nx = x + offset.x;
      const ny = y + offset.y;
      if (isValidCoord(nx, ny)) {
        const neighborDensity = getCell(nx, ny);
        const cost = neighborDensity.z + d.f32(offset.y) * gravityCost;
        if (isValidFlowOut(nx, ny)) {
          if (cost === leastCost) {
            dirChoices[dirChoiceCount] = d.vec2f(d.f32(offset.x), d.f32(offset.y));
            dirChoiceCount++;
          } else if (cost < leastCost) {
            leastCost = cost;
            dirChoices[0] = d.vec2f(d.f32(offset.x), d.f32(offset.y));
            dirChoiceCount = 1;
          }
        }
      }
    }

    const leastCostDir = dirChoices[d.u32(randf.sample() * d.f32(dirChoiceCount))];
    return d.vec2f(leastCostDir);
  };

  const flowFromCell = (myX: number, myY: number, x: number, y: number) => {
    "use gpu";
    if (!isValidCoord(x, y)) {
      return d.f32(0);
    }
    const src = getCell(x, y);
    const destPos = d.vec2i(x + d.i32(src.x), y + d.i32(src.y));
    const dest = getCell(destPos.x, destPos.y);
    const diff = src.z - dest.z;
    const baseOutFlow = std.min(std.max(0.01, 0.3 + diff * 0.1), src.z);
    const outFlow = std.length(src.xy) < 0.5 ? d.f32(0) : baseOutFlow;
    if (myX === x && myY === y) {
      // What stays behind after this cell steps away.
      return src.z - outFlow;
    }
    if (destPos.x === myX && destPos.y === myY) {
      return outFlow;
    }
    return d.f32(0);
  };

  const getMinimumInFlow = (x: number, y: number): number => {
    "use gpu";
    const gridSizeF = d.f32(GRID_SIZE);
    const radius = std.max(1, sourceParams.$.radius * gridSizeF);
    const sourcePos = d.vec2f(
      sourceParams.$.center.x * gridSizeF,
      sourceParams.$.center.y * gridSizeF,
    );
    const nearSource = std.distance(d.vec2f(d.f32(x), d.f32(y)), sourcePos) < radius;
    return nearSource ? sourceParams.$.intensity : d.f32(0);
  };

  const simulate = (xu: number, yu: number) => {
    "use gpu";
    const x = d.i32(xu);
    const y = d.i32(yu);
    const index = coordsToIndex(x, y);

    randf.seed2(d.vec2f(d.f32(index), time.$));

    const next = getCell(x, y);
    const nextVelocity = computeVelocity(x, y);
    next.x = nextVelocity.x;
    next.y = nextVelocity.y;

    next.z = flowFromCell(x, y, x, y);
    next.z += flowFromCell(x, y, x, y + 1);
    next.z += flowFromCell(x, y, x, y - 1);
    next.z += flowFromCell(x, y, x + 1, y);
    next.z += flowFromCell(x, y, x - 1, y);

    const minInflow = getMinimumInFlow(x, y);
    next.z = std.max(minInflow, next.z);

    outputGridSlot.$[index] = d.vec4f(next);
  };

  const initWorld = (xu: number, yu: number) => {
    "use gpu";
    const x = d.i32(xu);
    const y = d.i32(yu);
    // Ocean fills the lower half. Obstacles stay empty.
    const depth = 1 - d.f32(y) / (d.f32(GRID_SIZE) / 2);
    const value =
      isValidFlowOut(x, y) && y < d.i32(GRID_SIZE / 2)
        ? d.vec4f(0, 0, 10 + depth * 10, 0)
        : d.vec4f();
    outputGridSlot.$[coordsToIndex(x, y)] = d.vec4f(value);
  };

  // Same clip-space quad as the docs: uv.y is 0 at the bottom, where the ocean is.
  const vertexMain = tgpu.vertexFn({
    in: { idx: d.builtin.vertexIndex },
    out: { pos: d.builtin.position, uv: d.vec2f },
  })((input) => {
    "use gpu";
    const pos = [d.vec2f(1, 1), d.vec2f(-1, 1), d.vec2f(1, -1), d.vec2f(-1, -1)];
    const uv = [d.vec2f(1, 1), d.vec2f(0, 1), d.vec2f(1, 0), d.vec2f(0, 0)];
    return {
      pos: d.vec4f(pos[input.idx].x, pos[input.idx].y, 0.0, 1.0),
      uv: uv[input.idx],
    };
  });

  const fragmentMain = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    // uv.y == 1 would truncate to GRID_SIZE, one past the last cell.
    const x = d.i32(std.clamp(input.uv.x, 0, 0.999999) * d.f32(GRID_SIZE));
    const y = d.i32(std.clamp(input.uv.y, 0, 0.999999) * d.f32(GRID_SIZE));
    const cell = inputGridSlot.$[coordsToIndex(x, y)];
    const density = std.max(0, cell.z);

    const obstacleColor = d.vec4f(0.1, 0.1, 0.1, 1);
    const background = d.vec4f(0.9, 0.9, 0.9, 1);
    const firstColor = d.vec4f(0.2, 0.6, 1, 1);
    const secondColor = d.vec4f(0.2, 0.3, 0.6, 1);
    const thirdColor = d.vec4f(0.1, 0.2, 0.4, 1);
    const firstThreshold = d.f32(2);
    const secondThreshold = d.f32(10);
    const thirdThreshold = d.f32(20);

    const t1 = 1 - std.pow(1 - density / firstThreshold, d.f32(2));
    const colorBand1 = d.vec4f(std.mix(background, firstColor, t1));
    const colorBand2 = d.vec4f(
      std.mix(
        firstColor,
        secondColor,
        (density - firstThreshold) / (secondThreshold - firstThreshold),
      ),
    );
    const colorBand3 = d.vec4f(
      std.mix(
        secondColor,
        thirdColor,
        std.min((density - secondThreshold) / thirdThreshold, d.f32(1)),
      ),
    );
    // Nested ternaries with ctor calls are TGSL-invalid — chain std.select(f, t, cond).
    const densityColor = std.select(
      std.select(
        std.select(d.vec4f(background), colorBand3, density > secondThreshold),
        colorBand2,
        density > firstThreshold && density <= secondThreshold,
      ),
      colorBand1,
      density > 0 && density <= firstThreshold,
    );
    const color = std.select(densityColor, d.vec4f(obstacleColor), isInsideObstacle(x, y));
    return color;
  });

  const alpha = gridAlphaBuffer.as("readonly");
  const beta = gridBetaBuffer.as("readonly");
  const alphaMutable = gridAlphaBuffer.as("mutable");
  const betaMutable = gridBetaBuffer.as("mutable");

  const initPipeline = root
    .with(outputGridSlot, betaMutable)
    .createGuardedComputePipeline(initWorld);

  const simulateFromAlpha = root
    .with(inputGridSlot, alpha)
    .with(outputGridSlot, betaMutable)
    .createGuardedComputePipeline(simulate);

  const simulateFromBeta = root
    .with(inputGridSlot, beta)
    .with(outputGridSlot, alphaMutable)
    .createGuardedComputePipeline(simulate);

  const renderAlpha = root.with(inputGridSlot, alpha).createRenderPipeline({
    vertex: vertexMain,
    fragment: fragmentMain,
    primitive: { topology: "triangle-strip" },
    targets: { format },
  });

  const renderBeta = root.with(inputGridSlot, beta).createRenderPipeline({
    vertex: vertexMain,
    fragment: fragmentMain,
    primitive: { topology: "triangle-strip" },
    targets: { format },
  });

  gridAlphaBuffer.clear();
  gridBetaBuffer.clear();
  // `even` writes beta. The first frame flips to odd, reads that ocean, and
  // draws beta — the input of the step — the same pairing the docs use.
  initPipeline.dispatchThreads(GRID_SIZE, GRID_SIZE);

  let even = true;

  const draw = (pipeline: typeof renderAlpha) => {
    pipeline
      .withColorAttachment({
        view: context,
        clearValue: [0, 0, 0, 1],
        loadOp: "clear",
        storeOp: "store",
      })
      .draw(4);
  };

  let disposed = false;
  let intensity = 0.1;
  let radius = 0.01;
  let steps = 64;
  const readNum = (
    values: Readonly<Record<string, unknown>>,
    path: string,
    fallback: number,
  ): number => {
    const value = values[path];
    return typeof value === "number" && Number.isFinite(value) ? value : fallback;
  };

  return {
    dispose() {
      if (disposed) return;
      disposed = true;
      try {
        root.destroy();
      } catch {
        /* already gone */
      }
    },
    kind: "fluid",
    tune(values) {
      intensity = readNum(values, "intensity", 0.1);
      radius = readNum(values, "radius", 0.01);
      steps = Math.max(1, Math.round(readNum(values, "steps", 64)));
    },
    frame(seconds) {
      if (disposed) return;
      // The docs page runs 64 steps, then draws once. One step per frame
      // leaves the drip as a speck and the ocean still.
      sourceParams.write({ center: d.vec2f(0.5, 0.9), radius, intensity });
      time.write((seconds * 1000) % 1000);
      for (let step = 0; step < steps; step++) {
        even = !even;
        if (even) simulateFromAlpha.dispatchThreads(GRID_SIZE, GRID_SIZE);
        else simulateFromBeta.dispatchThreads(GRID_SIZE, GRID_SIZE);
      }
      draw(even ? renderAlpha : renderBeta);
    },
  };
}

// Simple shadow, from `rendering/simple-shadow`.
//
// A thin cuboid stands on a plane. A depth-only pass renders both into a
// comparison shadow map; the color pass samples it with percentage-closer
// filtering and shades with Phong. Meshes are the example's small indexed
// buffers, not a GPU-generated mesh. The docs site moves the light from a
// slider whose default is (-0.5, -0.7, -1), with the camera at x = -4.9.
// There is no slider here, so light X sweeps around that default. At
// seconds = 0 the direction, the camera, and the cuboid match the controls.

import tgpu, { d, std } from "@verx/typegpu";
import type { TgpuRoot } from "@verx/typegpu";
import { mat4 } from "wgpu-matrix";
import type { GpuRegion } from "@verx/webgpu";

export interface SimpleShadowProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "shadow";
  dispose(): void;
}

const Material = d.struct({
  ambient: d.vec3f,
  diffuse: d.vec3f,
  specular: d.vec3f,
  shininess: d.f32,
});

const VertexInfo = d.struct({
  position: d.vec4f,
  normal: d.vec4f,
});

const InstanceInfo = d.struct({
  modelMatrix: d.mat4x4f,
  material: Material,
});

const Camera = d.struct({
  projection: d.mat4x4f,
  view: d.mat4x4f,
  position: d.vec3f,
});

const DirectionalLight = d.struct({
  direction: d.vec3f,
  color: d.vec3f,
});

const VisParams = d.struct({
  shadowOnly: d.f32,
  lightDepth: d.f32,
});

const LightSpace = d.struct({
  viewProj: d.mat4x4f,
});

const bindGroupLayout = tgpu.bindGroupLayout({
  instanceInfo: { uniform: InstanceInfo },
});

const shadowSampleLayout = tgpu.bindGroupLayout({
  shadowMap: { texture: d.textureDepth2d() },
  comparisonSampler: { sampler: "comparison" },
});

const vertexLayout = tgpu.vertexLayout(d.arrayOf(VertexInfo));

type MaterialValue = d.Infer<typeof Material>;

function makeLightViewProj(lightDir: d.v3f, center: d.v3f = d.vec3f()) {
  const dir = std.normalize(lightDir);
  const eye = center.add(dir.mul(-10));
  const view = mat4.lookAt(eye, center, [0, 1, 0], d.mat4x4f());
  const proj = mat4.ortho(-2, 2, -2, 2, 0.1, 30, d.mat4x4f());
  return mat4.mul(proj, view, d.mat4x4f());
}

function createVertex(position: d.v3f, normal: d.v3f) {
  return VertexInfo({
    position: d.vec4f(position, 1),
    normal: d.vec4f(normal, 0),
  });
}

function createFaceVertices(
  positions: [number, number, number][],
  normal: [number, number, number],
) {
  return positions.map((pos) => createVertex(d.vec3f(...pos), d.vec3f(...normal)));
}

function createModelMatrix(position: d.v3f, rotation: d.v3f) {
  const modelMatrix = d.mat4x4f.identity();
  if (rotation[0] !== 0) mat4.rotateX(modelMatrix, rotation[0], modelMatrix);
  if (rotation[1] !== 0) mat4.rotateY(modelMatrix, rotation[1], modelMatrix);
  if (rotation[2] !== 0) mat4.rotateZ(modelMatrix, rotation[2], modelMatrix);
  return mat4.translate(modelMatrix, position, modelMatrix);
}

function createGeometry(
  root: TgpuRoot,
  vertices: ReturnType<typeof createVertex>[],
  indices: number[],
  material: MaterialValue,
  modelMatrix: d.m4x4f,
) {
  const vertexBuffer = root
    .createBuffer(vertexLayout.schemaForCount(vertices.length), vertices)
    .$usage("vertex");
  const indexBuffer = root.createBuffer(d.arrayOf(d.u16, indices.length), indices).$usage("index");
  const instanceInfo = root.createBindGroup(bindGroupLayout, {
    instanceInfo: root.createBuffer(InstanceInfo, { modelMatrix, material }).$usage("uniform"),
  });
  return { vertexBuffer, indexBuffer, instanceInfo, indexCount: indices.length };
}

function createPlane(options: {
  root: TgpuRoot;
  material: MaterialValue;
  size: [number, number];
  position: d.v3f;
  rotation: d.v3f;
}) {
  const w = options.size[0] / 2;
  const h = options.size[1] / 2;
  const vertices = createFaceVertices(
    [
      [-w, h, 0],
      [-w, -h, 0],
      [w, -h, 0],
      [w, h, 0],
    ],
    [0, 0, 1],
  );
  const indices = [0, 1, 3, 1, 2, 3];
  return createGeometry(
    options.root,
    vertices,
    indices,
    options.material,
    createModelMatrix(options.position, options.rotation),
  );
}

function createCuboid(options: {
  root: TgpuRoot;
  material: MaterialValue;
  size: [number, number, number];
  position: d.v3f;
  rotation: d.v3f;
}) {
  const w = options.size[0] / 2;
  const h = options.size[1] / 2;
  const depth = options.size[2] / 2;
  const vertices = [
    ...createFaceVertices(
      [
        [-w, -h, depth],
        [w, -h, depth],
        [w, h, depth],
        [-w, h, depth],
      ],
      [0, 0, 1],
    ),
    ...createFaceVertices(
      [
        [-w, -h, -depth],
        [-w, h, -depth],
        [w, h, -depth],
        [w, -h, -depth],
      ],
      [0, 0, -1],
    ),
    ...createFaceVertices(
      [
        [-w, -h, -depth],
        [-w, -h, depth],
        [-w, h, depth],
        [-w, h, -depth],
      ],
      [-1, 0, 0],
    ),
    ...createFaceVertices(
      [
        [w, -h, -depth],
        [w, h, -depth],
        [w, h, depth],
        [w, -h, depth],
      ],
      [1, 0, 0],
    ),
    ...createFaceVertices(
      [
        [-w, h, -depth],
        [-w, h, depth],
        [w, h, depth],
        [w, h, -depth],
      ],
      [0, 1, 0],
    ),
    ...createFaceVertices(
      [
        [-w, -h, -depth],
        [w, -h, -depth],
        [w, -h, depth],
        [-w, -h, depth],
      ],
      [0, -1, 0],
    ),
  ];
  const indices = [
    0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 8, 9, 10, 8, 10, 11, 12, 13, 14, 12, 14, 15, 16, 17, 18, 16,
    18, 19, 20, 21, 22, 20, 22, 23,
  ];
  return createGeometry(
    options.root,
    vertices,
    indices,
    options.material,
    createModelMatrix(options.position, options.rotation),
  );
}

export async function startSimpleShadow(region: GpuRegion): Promise<SimpleShadowProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never, alphaMode: "premultiplied" });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const aspect = region.width / Math.max(1, region.height);
  const eye = d.vec3f(-4.9, 2, 5);
  const cameraUniform = root.createUniform(Camera, {
    projection: mat4.perspective(Math.PI / 4, aspect, 0.1, 100, d.mat4x4f()),
    view: mat4.lookAt(eye, [0, 0, 0], [0, 1, 0], d.mat4x4f()),
    position: eye,
  });
  const paramsUniform = root.createUniform(VisParams, {
    shadowOnly: 0,
    lightDepth: 0,
  });
  const light = root.createUniform(DirectionalLight, {
    direction: d.vec3f(-0.5, -0.7, -1),
    color: d.vec3f(1),
  });
  const lightSpaceUniform = root.createUniform(LightSpace, {
    viewProj: makeLightViewProj(d.vec3f(-0.5, -0.7, -1)),
  });

  const shadowVert = tgpu.vertexFn({
    in: { position: d.vec4f },
    out: { pos: d.builtin.position },
  })((input) => {
    "use gpu";
    const world = bindGroupLayout.$.instanceInfo.modelMatrix.mul(input.position);
    const clip = lightSpaceUniform.$.viewProj.mul(world);
    return { pos: clip };
  });

  const mainVert = tgpu.vertexFn({
    in: { position: d.vec4f, normal: d.vec4f },
    out: { pos: d.builtin.position, normal: d.vec4f, worldPos: d.vec3f },
  })((input) => {
    "use gpu";
    const modelMatrixUniform = bindGroupLayout.$.instanceInfo.modelMatrix;
    const worldPos = modelMatrixUniform.mul(input.position);
    const viewPos = cameraUniform.$.view.mul(worldPos);
    const clipPos = cameraUniform.$.projection.mul(viewPos);
    return {
      pos: clipPos,
      normal: modelMatrixUniform.mul(input.normal),
      worldPos: worldPos.xyz,
    };
  });

  const mainFrag = tgpu.fragmentFn({
    in: { normal: d.vec4f, worldPos: d.vec3f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    const instanceInfo = bindGroupLayout.$.instanceInfo;
    const N = std.normalize(input.normal.xyz);
    const L = std.normalize(std.neg(light.$.direction));
    const V = std.normalize(cameraUniform.$.position.sub(input.worldPos));
    const R = std.reflect(std.neg(L), N);

    const lp4 = lightSpaceUniform.$.viewProj.mul(d.vec4f(input.worldPos, 1));
    const ndc = lp4.xyz.div(lp4.w);
    const uv = d.vec2f(ndc.xy.mul(0.5).add(0.5).x, 1 - ndc.xy.mul(0.5).add(0.5).y);
    const currentDepth = ndc.z;
    const inBounds = std.all(std.ge(uv, d.vec2f(0, 0))) && std.all(std.le(uv, d.vec2f(1, 1)));

    let shadowFactor = std.textureSampleCompare(
      shadowSampleLayout.$.shadowMap,
      shadowSampleLayout.$.comparisonSampler,
      uv,
      currentDepth,
    );
    if (!inBounds) shadowFactor = d.f32(1);

    const ambient = instanceInfo.material.ambient.mul(light.$.color);
    const diff = std.max(0, std.dot(N, L));
    const diffuse = instanceInfo.material.diffuse.mul(light.$.color).mul(diff);
    const spec = std.pow(std.max(0, std.dot(V, R)), instanceInfo.material.shininess);
    const specular = instanceInfo.material.specular.mul(light.$.color).mul(spec);
    const finalColor = ambient.add(diffuse.add(specular).mul(shadowFactor));
    if (paramsUniform.$.shadowOnly === 1) return d.vec4f(d.vec3f(shadowFactor), 1);
    if (paramsUniform.$.lightDepth === 1) {
      const remappedDepth = std.clamp((currentDepth - 0.2) / (0.7 - 0.2), 0, 1);
      return d.vec4f(d.vec3f(remappedDepth), 1);
    }
    return d.vec4f(finalColor, 1);
  });

  const pipeline = root.createRenderPipeline({
    attribs: vertexLayout.attrib,
    vertex: mainVert,
    fragment: mainFrag,
    targets: { format },
    primitive: { cullMode: "back" },
    depthStencil: {
      format: "depth32float",
      depthWriteEnabled: true,
      depthCompare: "less",
    },
    multisample: { count: 4 },
  });

  const shadowPipeline = root.createRenderPipeline({
    attribs: vertexLayout.attrib,
    vertex: shadowVert,
    primitive: { cullMode: "back" },
    depthStencil: {
      format: "depth32float",
      depthWriteEnabled: true,
      depthCompare: "less",
      depthBias: 1,
      depthBiasSlopeScale: 4,
      depthBiasClamp: 0,
    },
  });

  const planeMaterial: MaterialValue = {
    ambient: d.vec3f(0.1, 0.1, 0.1),
    diffuse: d.vec3f(0.8, 0.7, 0.7),
    specular: d.vec3f(1, 1, 1),
    shininess: 32,
  };
  const floorMaterial: MaterialValue = {
    ambient: d.vec3f(0.1, 0.1, 0.1),
    diffuse: d.vec3f(0.5, 0.4, 0.7),
    specular: d.vec3f(0.8, 0.5, 0.1),
    shininess: 16,
  };
  const geometries = [
    createCuboid({
      root,
      material: planeMaterial,
      size: [1, 1, 0.3],
      position: d.vec3f(0, 0.5, 0),
      rotation: d.vec3f(0, 0, 0),
    }),
    createPlane({
      root,
      material: floorMaterial,
      size: [5, 5],
      position: d.vec3f(0, 0, 0),
      rotation: d.vec3f(-Math.PI / 2, 0, 0),
    }),
  ];

  const shadowMap = root
    .createTexture({ size: [2048, 2048], format: "depth32float" })
    .$usage("render", "sampled");
  const shadowBindGroup = root.createBindGroup(shadowSampleLayout, {
    shadowMap,
    comparisonSampler: root.createComparisonSampler({
      compare: "less-equal",
      magFilter: "linear",
      minFilter: "linear",
    }),
  });

  let size = { width: 0, height: 0 };
  let texWidth = 1;
  let texHeight = 1;
  let msaa = root
    .createTexture({ size: [texWidth, texHeight], format, sampleCount: 4 })
    .$usage("render");
  let depth = root
    .createTexture({ size: [texWidth, texHeight], format: "depth32float", sampleCount: 4 })
    .$usage("render");

  const fitTargets = (): void => {
    const width = Math.max(1, region.pixelWidth);
    const height = Math.max(1, region.pixelHeight);
    if (width === size.width && height === size.height) return;
    msaa.destroy();
    depth.destroy();
    size = { width, height };
    msaa = root.createTexture({ size: [width, height], format, sampleCount: 4 }).$usage("render");
    depth = root
      .createTexture({ size: [width, height], format: "depth32float", sampleCount: 4 })
      .$usage("render");
    cameraUniform.patch({
      projection: mat4.perspective(
        Math.PI / 4,
        region.width / Math.max(1, region.height),
        0.1,
        100,
        d.mat4x4f(),
      ),
    });
  };

  let disposed = false;
  let speed = 0.55;
  let shadowOnly = false;
  let lightDepth = false;
  const readNum = (
    values: Readonly<Record<string, unknown>>,
    path: string,
    fallback: number,
  ): number => {
    const value = values[path];
    return typeof value === "number" && Number.isFinite(value) ? value : fallback;
  };
  const readBool = (
    values: Readonly<Record<string, unknown>>,
    path: string,
    fallback: boolean,
  ): boolean => {
    const value = values[path];
    return typeof value === "boolean" ? value : fallback;
  };

  return {
    dispose() {
      if (disposed) return;
      disposed = true;
      try {
        msaa?.destroy?.();
      } catch {
        /* already gone */
      }
      try {
        depth?.destroy?.();
      } catch {
        /* already gone */
      }
      try {
        root.destroy();
      } catch {
        /* already gone */
      }
    },
    kind: "shadow",
    tune(values) {
      speed = readNum(values, "speed", 0.55);
      shadowOnly = readBool(values, "shadowOnly", false);
      lightDepth = readBool(values, "lightDepth", false);
    },
    frame(seconds) {
      if (disposed) return;
      fitTargets();
      paramsUniform.write({ shadowOnly: shadowOnly ? 1 : 0, lightDepth: lightDepth ? 1 : 0 });
      const direction = d.vec3f(-0.5 + Math.sin(seconds * speed) * 1.1, -0.7, -1);
      light.patch({ direction });
      lightSpaceUniform.patch({ viewProj: makeLightViewProj(direction) });

      const encoder = root["~unstable"].createCommandEncoder();
      const shadowPass = encoder.beginRenderPass({
        depthStencilAttachment: { view: shadowMap },
      });
      shadowPass.setPipeline(shadowPipeline);
      for (const geometry of geometries) {
        shadowPass.setBindGroup(bindGroupLayout, geometry.instanceInfo);
        shadowPass.setVertexBuffer(vertexLayout, geometry.vertexBuffer);
        shadowPass.setIndexBuffer(geometry.indexBuffer, "uint16");
        shadowPass.drawIndexed(geometry.indexCount);
      }
      shadowPass.end();

      const mainPass = encoder.beginRenderPass({
        colorAttachments: [{ view: msaa, resolveTarget: context }],
        depthStencilAttachment: { view: depth },
      });
      mainPass.setPipeline(pipeline);
      mainPass.setBindGroup(shadowSampleLayout, shadowBindGroup);
      for (const geometry of geometries) {
        mainPass.setBindGroup(bindGroupLayout, geometry.instanceInfo);
        mainPass.setVertexBuffer(vertexLayout, geometry.vertexBuffer);
        mainPass.setIndexBuffer(geometry.indexBuffer, "uint16");
        mainPass.drawIndexed(geometry.indexCount);
      }
      mainPass.end();
      encoder.submit();
    },
  };
}

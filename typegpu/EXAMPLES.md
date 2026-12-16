# TypeGPU 示例覆盖

来源是 `TypeGPU/apps/typegpu-docs/src/examples` 下每一个带 `meta.json` 的目录，一共 **97** 个。侧栏接到 `example-gpu-workbench` 的 TypeGPU tab。DOM 控件（`defineControls`、`ResizeObserver`、`requestAnimationFrame`）不搬。帧走 `onFrame`，时间是 `frame(seconds)`。

自写、上游没有同名目录的四项：Cube、Uniform、Compute、SDF。

## 已接入

| 侧栏        | 上游                                | 这条路径在测什么                                 |
| ----------- | ----------------------------------- | ------------------------------------------------ |
| Cube        | 自写                                | 索引网格、深度、背面剔除                         |
| Triangle    | `simple/triangle`                   | 顶点色，`draw(3)`                                |
| Uniform     | 自写                                | 全屏三角形，每帧一个 `vec4`                      |
| Compute     | 自写                                | storage 写入后再由片元读回                       |
| Boids       | `simulation/boids`                  | 1000 实例，`stepMode: "instance"`，可变 storage  |
| Stencil     | `simple/stencil`                    | `stencil8`，写入 pass 没有 fragment              |
| Confetti    | `simulation/confetti`               | `triangle-strip`，实例步长                       |
| Tiles       | `simple/gradient-tiles`             | 全屏三角形，片元里的 span uniform                |
| Square      | `simple/square`                     | 索引四边形，`drawIndexed(6)`                     |
| Noise       | `rendering/perlin-noise`            | `@typegpu/noise` 的 `perlin3d`                   |
| Spin        | `react/spinning-triangle`           | 旋转三角形。不装 `@typegpu/react`                |
| SDF         | 自写                                | `@typegpu/sdf` 的 `sdDisk`                       |
| Two Boxes   | `rendering/two-boxes`               | 两个方块、地面、深度、4× MSAA                    |
| Triangle GL | `simple/triangle-gl`                | 紫到蓝的三角形                                   |
| Texture GL  | `simple/texture-gl`                 | 4×4 调色板，扭曲后再过镜头                       |
| Oklab       | `simple/oklab`                      | Oklab 切片，色相随时间转                         |
| Vaporrave   | `simple/vaporrave`                  | 圆点地面和带噪声的蓝球                           |
| Shift       | `react/shifting-gradient`           | 全屏 Oklab 渐变                                  |
| Wind        | `simulation/wind-map`               | 1000 个粒子的拖尾                                |
| Smoky       | `rendering/smoky-triangle`          | Perlin 扭曲的三角形                              |
| Ray March   | `rendering/ray-marching`            | 变形球、旋转框、棋盘地面、软阴影                 |
| Disco       | `rendering/disco`                   | 默认 pattern1                                    |
| Life        | `simulation/game-of-life`           | tiled，64×64，每帧一代                           |
| Circles     | `geometry/circles`                  | 1000 个实例圆盘，4× MSAA                         |
| Fn Viz      | `rendering/function-visualizer`     | 三条默认曲线和灰色坐标轴                         |
| Area Light  | `rendering/area-light`              | 矩形光的 LTC，盒子、球和水面                     |
| Box RT      | `rendering/box-raytracing`          | 7³ 盒子光线步进，按 region 尺寸画                |
| Shadow      | `rendering/simple-shadow`           | 深度阴影贴图，薄方块在紫色地面上                 |
| Xor         | `rendering/xor-dev-centrifuge-2`    | Centrifuge 2，直接画进 region                    |
| Runner      | `rendering/xor-dev-runner`          | 折线隧道，每秒前进 0.6，长边 480                 |
| Bitonic     | `algorithms/bitonic-sort`           | GPU 双调排序，灰度格子，4 秒一轮                 |
| Matmul      | `algorithms/matrix-multiplication`  | GPU 矩阵乘，三块带字的格子                       |
| Slime       | `simulation/slime-mold`             | 20 万个 agent，每帧一步，长边 512                |
| Chart       | `algorithms/concurrent-chart`       | 前缀和的 JS / GPU 时间柱，五种规模               |
| Voronoi     | `algorithms/jump-flood-voronoi`     | GPU jump flood，长边 512                         |
| Matmul Next | `algorithms/matrix-next`            | 分块 compute 的矩阵乘，三块格子                  |
| Fluid       | `simulation/fluid-double-buffering` | 256² 双缓冲流体，默认滴点，每帧 64 步后画一次    |
| JFA         | `algorithms/jump-flood-distance`    | 有符号距离，GPU jump flood，长边 512             |
| Slime 3D    | `simulation/slime-mold-3d`          | 80 万 agent，256³ 体纹理，步进长边 480           |
| Lines       | `geometry/lines-combinations`       | 变宽折线。`@typegpu/geometry` 内联，用第一组测试 |

`react/confetti` 不另做一条。画面是上面的 Confetti。

## 和官方不同

这些侧栏项在跑，但路径或画面和文档站不完全相同。

- **Triangle GL。** 官方 `initWithGL()`。这里是 `tgpu.init()` 加顶点缓冲。顶点位置、UV、紫到蓝混合与官方相同。
- **Texture GL。** 官方 `texture.write` 的行宽是 **16** 字节。多行拷贝要求 `bytesPerRow` 是 **256** 的倍数，紧凑行会被拒绝，纹理保持清空。这里用同一组 **16** 个颜色画进 4×4 纹理。后面的扭曲和镜头与官方相同。
- **Vaporrave。** 地板是平面求交，不是 1000 步球体追踪去碰平面。辉光按步长加权。步进目标用窗口的逻辑尺寸，长边最多 **800**。格子中心距离用平方和开方，不用 `pow(负数, 2)`。
- **Ray March。** 步进 **1000** 次，软阴影 **100** 次。画在长边 **480** 的纹理上，再采样到 region。采样时 V 翻转：顶点 UV 的 0 在窗口底部，纹理 v 的 0 在顶部。
- **Life。** 官方控件的初值是 bitpacked、边长 1024。脚本在控件生效前调用的是 tiled、**64**。这里固定 tiled、**64×64**。没有缩放、画笔、时间戳查询。显示用 `texture_2d<u32>` 的 `textureLoad`。只读 `r32uint` storage 绑定会把管线布局标成无效。
- **Two Boxes。** 官方用鼠标转轨道。这里用帧时间转轨道和方块。
- **Spin、Shift。** 不装 `@typegpu/react`。`useFrame` 换成 `frame(seconds)`。
- **Disco。** 只有默认 pattern1，没有图案切换。
- **Smoky。** 不用 `rgba16float` 的 HDR 画布。锐度用默认值。
- **Wind。** 每帧一步，和官方每个动画帧一步相同。
- **SDF。** 自写的圆盘。不是文档站里的 SDF 页面。
- **Circles。** `@typegpu/geometry` 在官方仓库里是 `private`，npm 上没有这个包（`0.12.1` 返回 404）。圆盘细分因此内联在场景文件里，算法与 `circle` / `circleVertexCount` 相同。着色器没有时间输入，圆盘不移动。
- **Fn Viz。** 三条默认曲线。拖动和滚轮走宿主指针：`__holtPointer` 和 `onWheel`，命中这块 region 的节点才移动相机。
- **Area Light。** 相机、曝光 **1.12**、环境 **0.25**、三盏灯用示例默认值。disco 灯关着。两张 64×64 的 GGX 表内联成 `rgba16float` 纹理。盒子和球的表放在 storage buffer 里。顶点仍由 compute 着色器生成。`textureSampleLevel` 的 LOD 用 `f32`，Naga 不接受整数 level。
- **Box RT。** 步进按 region 的尺寸画，再采样时 V 翻转。长边压到 480 会把格子糊掉。
- **Shadow。** 灯光的 X 随 `frame(seconds)` 绕 **-0.5** 扫。没有鼠标拖灯。
- **Runner。** 步进画在长边 **480** 的纹理上，采样时 V 翻转。自动前进 **0.6** 单位/秒。
- **Cube、Uniform、Compute。** 上游没有同名目录。

## 未接入

### 不迁

**Three.js，9 个。** 不把 Three 的场景图接进这个运行时。

`threejs/attractors`、`compute-cloth`、`compute-geometry`、`compute-particles`、`compute-particles-snow`、`simple`、`test-reused-functions`、`texture-access`、`varyings`。

**文档站探针，14 个。** 不是可看的场景。

`test/buffer-write-benchmark`、`dispatch`、`log-test`、`prefix-scan`、`prng-cpu-gpu`、`sdf-docs-examples`、`texture-compose`、`texture-mipmaps`、`texture-write`、`texture-write-3d`、`tgsl-parsing-test`、`triangle-targets`、`uniformity`、`wgsl-resolution`。

**摄像头，6 个。** `getUserMedia` / `HTMLVideoElement`。宿主没有 `importExternalTexture`。

`image-processing/camera-thresholding`、`chroma-keying`、`background-segmentation`、`selfie-segmentation`、`monocular-light-injection`、`image-tuning`。

**外部图片或模型，不换一张别的图。**

- `simple/liquid-glass`、`image-processing/blur`、`image-processing/ascii-filter`、`simulation/stable-fluid`：`plums.jpg` / `ImageBitmap`。
- `simple/mesh-skinning`：`DemoModel.glb`。
- `rendering/phong-reflection`：OBJ，经 `@loaders.gl/obj` 加载。
- `rendering/triplanar-mapping`、`simulation/gravity`、`algorithms/genetic-racing`、`rendering/jelly-slider`：示例自己的位图。

**没有画面。** `simple/increment` 只把一个 `u32` 加一后读回。

### 还没迁

这些没有外部图片，还没接到侧栏。

- `simple/ripple-cube`
- `rendering/clouds`（256³ 体纹理，宿主已能建 3D 纹理后再接）
- `rendering/trippy-raymarching`、`suika-sdf`、`render-bundles`、`render-bundles-with`、`jelly-switch`、`point-light-shadow`、`pom`
- `rendering/3d-fish`、`os-awards`、`global-illumination`、`caustics`、`caustics-gl`、`cubemap-reflection`、`radiance-cascades`、`radiance-cascades-drawing`
- `simulation/fluid-with-atomics`
- `algorithms/mnist-inference`、`probability`

## 宿主缺口

这些调用按名拒绝，示例用到就会失败：

- `GPUDevice.importExternalTexture`
- `GPUQueue.copyExternalImageToTexture`
- occlusion query（`createQuerySet({ type: "occlusion" })`）

只读 storage texture 需要设备特性 `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`。没有这位置位时，绑定组布局无效，`createRenderPipeline` 只报 layout is invalid。Life 的显示绑定改成了 sampled `texture_2d<u32>`。

`createTexture` 接受 `dimension`（`1d` / `2d` / `3d`）和 `size.depthOrArrayLayers`。`rendering/clouds` 还没迁，它要一张 **256³** 的 `rgba8unorm` 体纹理。宿主重建之后可以按这张 3D 纹理来接，不再改成二维图集。

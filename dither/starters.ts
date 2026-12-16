import type { GpuRegion } from "@verx/webgpu";
import type { DitherProgram } from "./host.ts";
import type { DitherSceneId } from "./scenes.ts";
import { startGradient } from "./gradient.ts";
import { startNoise } from "./noise.ts";
import { startWaves } from "./waves.ts";
import { startPlasma } from "./plasma.ts";
import { startGlow } from "./glow.ts";
import { startStarfield } from "./starfield.ts";
import { startRipples } from "./ripples.ts";
import { startTunnel } from "./tunnel.ts";
import { startSilk } from "./silk.ts";
import { startEclipse } from "./eclipse.ts";
import { startBeams } from "./beams.ts";
import { startAurora } from "./aurora.ts";
import { startSmoke } from "./smoke.ts";
import { startHorizon } from "./horizon.ts";
import { startMesh } from "./mesh.ts";
import { startMetaballs } from "./metaballs.ts";
import { startRidgelines } from "./ridgelines.ts";
import { startContours } from "./contours.ts";
import { startRetroGrid } from "./retro-grid.ts";
import { startHalftone } from "./halftone.ts";
import { startFade } from "./fade.ts";
import { startOrb } from "./orb.ts";
import { startLoader } from "./loader.ts";
import { startSkeleton } from "./skeleton.ts";
import { startProgress } from "./progress.ts";
import { startDivider } from "./divider.ts";
import { startBarChart } from "./bar-chart.ts";
import { startAreaChart } from "./area-chart.ts";
import { startSparkline } from "./sparkline.ts";
import { startGauge } from "./gauge.ts";
import { startHeatmap } from "./heatmap.ts";
import { startDonut } from "./donut.ts";
import { startRadar } from "./radar.ts";
import { startUptime } from "./uptime.ts";
import { startLineChart } from "./line-chart.ts";
import { startDitherText } from "./dither-text.ts";
import { startDissolveText } from "./dissolve-text.ts";
import { startScrambleText } from "./scramble-text.ts";
import { startDitherNumber } from "./dither-number.ts";
import { startDitherImage } from "./dither-image.ts";
import { startImageCompare } from "./image-compare.ts";
import { startScrollReveal } from "./scroll-reveal.ts";
import { startLogo } from "./logo.ts";
import { startAvatar } from "./avatar.ts";
import { startEmpty } from "./empty.ts";
import { startNotFound } from "./not-found.ts";
import { startCard } from "./card.ts";
import { startButton } from "./button.ts";
import { startCartesian } from "./cartesian.ts";
import { startStatCard } from "./stat-card.ts";
import { startMarquee } from "./marquee.ts";
import { startGlobe } from "./globe.ts";
import { startDotMap } from "./dot-map.ts";

export function startScene(region: GpuRegion, id: DitherSceneId): Promise<DitherProgram> {
  switch (id) {
    case "noise":
      return startNoise(region);
    case "waves":
      return startWaves(region);
    case "plasma":
      return startPlasma(region);
    case "glow":
      return startGlow(region);
    case "starfield":
      return startStarfield(region);
    case "ripples":
      return startRipples(region);
    case "tunnel":
      return startTunnel(region);
    case "silk":
      return startSilk(region);
    case "eclipse":
      return startEclipse(region);
    case "beams":
      return startBeams(region);
    case "aurora":
      return startAurora(region);
    case "smoke":
      return startSmoke(region);
    case "horizon":
      return startHorizon(region);
    case "mesh":
      return startMesh(region);
    case "metaballs":
      return startMetaballs(region);
    case "ridgelines":
      return startRidgelines(region);
    case "contours":
      return startContours(region);
    case "retro-grid":
      return startRetroGrid(region);
    case "halftone":
      return startHalftone(region);
    case "fade":
      return startFade(region);
    case "orb":
      return startOrb(region);
    case "loader":
      return startLoader(region);
    case "skeleton":
      return startSkeleton(region);
    case "progress":
      return startProgress(region);
    case "divider":
      return startDivider(region);
    case "bar-chart":
      return startBarChart(region);
    case "area-chart":
      return startAreaChart(region);
    case "sparkline":
      return startSparkline(region);
    case "gauge":
      return startGauge(region);
    case "heatmap":
      return startHeatmap(region);
    case "donut":
      return startDonut(region);
    case "radar":
      return startRadar(region);
    case "uptime":
      return startUptime(region);
    case "line-chart":
      return startLineChart(region);
    case "dither-text":
      return startDitherText(region);
    case "dissolve-text":
      return startDissolveText(region);
    case "scramble-text":
      return startScrambleText(region);
    case "dither-number":
      return startDitherNumber(region);
    case "dither-image":
      return startDitherImage(region);
    case "image-compare":
      return startImageCompare(region);
    case "scroll-reveal":
      return startScrollReveal(region);
    case "logo":
      return startLogo(region);
    case "avatar":
      return startAvatar(region);
    case "empty":
      return startEmpty(region);
    case "not-found":
      return startNotFound(region);
    case "card":
      return startCard(region);
    case "button":
      return startButton(region);
    case "cartesian":
      return startCartesian(region);
    case "stat-card":
      return startStatCard(region);
    case "marquee":
      return startMarquee(region);
    case "globe":
      return startGlobe(region);
    case "dot-map":
      return startDotMap(region);
    case "gradient-radial":
      return startGradient(region, {
        mode: "radial",
        centerX: 0.5,
        centerY: 1.15,
        radius: 0.5,
        from: 1,
        to: 0,
      });
    case "gradient-conic":
      return startGradient(region, { mode: "conic", angle: 45, matrix: "blue-noise", noise: 0.15 });
    default:
      return startGradient(region, { mode: "linear", angle: 160, to: 0.85 });
  }
}

import * as THREE from "three";
import type { PhotoView } from "./types";

const outerCosine = Math.cos(THREE.MathUtils.degToRad(50));
const innerCosine = Math.cos(THREE.MathUtils.degToRad(30));
const fullColorAngle = THREE.MathUtils.degToRad(7);
const detailOnlyAngle = THREE.MathUtils.degToRad(21);
const fullCoverageAngle = THREE.MathUtils.degToRad(2);
const featheredAngle = THREE.MathUtils.degToRad(9);

export function measuredColorFraction(angle: number) {
  return 1 - 0.95 * THREE.MathUtils.smoothstep(angle, fullColorAngle, detailOnlyAngle);
}

export function measuredCoverageFraction(angle: number) {
  return 1 - THREE.MathUtils.smoothstep(angle, fullCoverageAngle, featheredAngle);
}

// The base atlas supplies the weight left over at the angular cutoff or where
// the source pixel's visibility alpha is low. All angles are in the head frame.
export function photoViewWeights(
  cosines: number[],
  active: boolean[],
  result: Float32Array,
) {
  let total = 0;
  let coverage = 0;
  for (let i = 0; i < cosines.length; i++) {
    const cosine = THREE.MathUtils.clamp(cosines[i], -1, 1);
    const support = active[i]
      ? THREE.MathUtils.smoothstep(cosine, outerCosine, innerCosine)
      : 0;
    coverage = Math.max(coverage, support);
    // Inverse angular distance strongly prefers a nearby measured view, while
    // a tie between two cameras is continuous through the middle of an orbit.
    result[i] = support / Math.pow(Math.max(0.0001, 1 - cosine), 1.5);
    total += result[i];
  }
  for (let i = 0; i < cosines.length; i++) {
    result[i] *= total > 0 ? coverage / total : 0;
  }
}

export class PhotoViews {
  private views: PhotoView[];
  private directions: THREE.Vector3[];
  private cosine: number[];
  private available: boolean[];
  private weights: Float32Array;
  private colorFraction: Float32Array;
  private coverageFraction: Float32Array;
  private coverageChannels: Int32Array;
  private coverageSampler: { value: THREE.Texture | null } = { value: null };
  private packedAlpha: { value: boolean };
  private useCoverage = { value: false };
  private needsDetail = { value: false };
  private matchColor = { value: true };
  private textures: THREE.Texture[] = [];
  private samplers: { value: THREE.Texture | null }[];
  private disposed = false;
  ready?: Promise<void[]>;

  constructor(views: PhotoView[], private coverageUrl?: string) {
    this.packedAlpha = { value: Boolean(coverageUrl) };
    this.views = views.filter((view) =>
      view.url && view.direction?.length === 3 &&
      view.direction.every(Number.isFinite) && Math.hypot(...view.direction) > 0,
    ).slice(0, 4);
    this.directions = this.views.map((view) =>
      new THREE.Vector3(...view.direction).normalize(),
    );
    this.cosine = this.views.map(() => 0);
    this.available = this.views.map(() => false);
    this.weights = new Float32Array(this.views.length);
    this.colorFraction = new Float32Array(this.views.length);
    this.coverageFraction = new Float32Array(this.views.length);
    const slots = ["front", "right45", "left45", "bottom"];
    this.coverageChannels = Int32Array.from(this.views, (view) => slots.indexOf(view.slot ?? ""));
    this.samplers = this.views.map(() => ({ value: null }));
  }

  get count() {
    return this.views.length;
  }

  load(anisotropy: number, redraw: () => void) {
    const loader = new THREE.TextureLoader();
    const loads = this.views.map(async (view, i) => {
      const texture = await loader.loadAsync(view.url);
      if (this.disposed) {
        texture.dispose();
        return;
      }
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.anisotropy = anisotropy;
      texture.needsUpdate = true;
      this.samplers[i].value = texture;
      this.available[i] = true;
      this.textures.push(texture);
      redraw();
    });
    if (this.coverageUrl) {
      loads.push(loader.loadAsync(this.coverageUrl).then((texture) => {
        if (this.disposed) {
          texture.dispose();
          return;
        }
        texture.colorSpace = THREE.NoColorSpace;
        texture.anisotropy = anisotropy;
        this.coverageSampler.value = texture;
        this.textures.push(texture);
        redraw();
      }));
    }
    // The base atlas and independently available photographs remain usable
    // when an optional texture is absent on disk.
    this.ready = Promise.all(loads.map((load) => load.catch(() => {})));
  }

  aim(direction: THREE.Vector3, sourceSlot?: string) {
    const exact = sourceSlot ? this.views.findIndex((view) => view.slot === sourceSlot) : -1;
    if (exact >= 0) {
      this.weights.fill(0);
      this.weights[exact] = this.available[exact] ? 1 : 0;
      this.colorFraction[exact] = 1;
      this.useCoverage.value = this.coverageSampler.value !== null && this.coverageChannels[exact] >= 0;
      this.coverageFraction.fill(0);
      this.coverageFraction[exact] = this.useCoverage.value ? 1 : 0;
      this.needsDetail.value = false;
      this.matchColor.value = false;
      return;
    }
    this.directions.forEach((source, i) => {
      this.cosine[i] = source.dot(direction);
      const angle = Math.acos(THREE.MathUtils.clamp(this.cosine[i], -1, 1));
      this.colorFraction[i] = measuredColorFraction(angle);
      this.coverageFraction[i] = this.coverageSampler.value && this.coverageChannels[i] >= 0
        ? measuredCoverageFraction(angle) : 0;
    });
    photoViewWeights(this.cosine, this.available, this.weights);
    this.matchColor.value = true;
    this.needsDetail.value = this.weights.some((w, i) => w > 0 && this.colorFraction[i] < 1);
    this.useCoverage.value = this.weights.some((w, i) => w > 0 && this.coverageFraction[i] > 0);
  }

  attach(shader: Parameters<THREE.Material["onBeforeCompile"]>[0]) {
    if (!this.count) return;
    shader.uniforms.photoViewWeight = { value: this.weights };
    shader.uniforms.photoViewColor = { value: this.colorFraction };
    shader.uniforms.photoNeedsDetail = this.needsDetail;
    shader.uniforms.photoMatchColor = this.matchColor;
    shader.uniforms.photoCoverage = this.coverageSampler;
    shader.uniforms.photoPackedAlpha = this.packedAlpha;
    shader.uniforms.photoCoverageWeight = { value: this.coverageFraction };
    shader.uniforms.photoCoverageChannel = { value: this.coverageChannels };
    shader.uniforms.photoUseCoverage = this.useCoverage;
    this.samplers.forEach((sampler, i) => {
      shader.uniforms["photoView" + i] = sampler;
    });
    // Sampler indexing must be constant on WebGL. Each RGB lookup is decoded
    // from sRGB by the GPU; visibility is the unmodified linear alpha channel.
    const declarations = this.samplers
      .map((_, i) => "uniform sampler2D photoView" + i + ";").join("\n");
    const samples = this.samplers.map((_, i) => `
      if (photoViewWeight[${i}] > 0.0) {
        vec4 viewSample = texture2D(photoView${i}, vMapUv);
        // A matching UV footprint on both mip chains separates lighting
        // from fine luminance detail even when the atlases differ in size.
        vec4 viewLow = textureLod(photoView${i}, vMapUv, photoLowLod(photoView${i}));
        // Each photograph has its own exposure and white balance. Carry its
        // broad colour onto the shared atlas so turning the head blends only
        // fine detail, never a shift in skin tone or brightness.
        vec3 colorMatch = clamp((atlasLow + 0.004) / (viewLow.rgb + 0.004), 0.55, 1.8);
        vec3 sourceColor = viewSample.rgb * mix(vec3(1.0), colorMatch,
          photoMatchColor ? smoothstep(0.25, 0.85, safeVisibility(viewLow.a)) : 0.0);
        if (photoViewColor[${i}] < 1.0) {
          float viewBand = photoLogLuma(viewSample.rgb) - photoLogLuma(viewLow.rgb);
          float gain = clamp(viewBand - atlasBand, -0.22, 0.22);
          // Bound the contrast where two visible surfaces meet. A mip
          // footprint crossing a visibility boundary carries unreliable detail.
          gain *= 0.48 * filteredDetail * smoothstep(0.25, 0.85, safeVisibility(viewLow.a));
          sourceColor = mix(atlasColor * exp(gain), sourceColor, photoViewColor[${i}]);
        }
        float visibility = safeVisibility(viewSample.a);
        if (photoCoverageWeight[${i}] > 0.0) {
          visibility = mix(visibility, measuredCoverage[photoCoverageChannel[${i}]], photoCoverageWeight[${i}]);
        }
        measuredPhotoWeight += photoViewWeight[${i}] * visibility;
        diffuseColor.rgb += photoViewWeight[${i}] * visibility * (sourceColor - atlasColor);
      }`).join("\n");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>
        #ifdef USE_MAP
          #define HAS_PHOTO_CONFIDENCE
          uniform float photoViewWeight[${this.count}];
          uniform float photoViewColor[${this.count}];
          uniform bool photoNeedsDetail;
          uniform bool photoMatchColor;
          uniform bool photoUseCoverage;
          uniform bool photoPackedAlpha;
          uniform sampler2D photoCoverage;
          uniform int photoCoverageChannel[${this.count}];
          uniform float photoCoverageWeight[${this.count}];
          ${declarations}
          float safeVisibility(float alpha) {
            return photoPackedAlpha ? clamp((alpha * 255.0 - 128.0) / 127.0, 0.0, 1.0) : alpha;
          }
          const float photoBandWidth = 0.006;
          float photoLowLod(sampler2D atlas) {
            return max(0.0, log2(float(textureSize(atlas, 0).x) * photoBandWidth));
          }
          float photoLogLuma(vec3 color) {
            return log(0.012 + dot(color, vec3(0.2126, 0.7152, 0.0722)));
          }
        #endif`)
      .replace("#include <map_fragment>", `#include <map_fragment>
        #ifdef USE_MAP
          vec3 atlasColor = diffuseColor.rgb;
          float measuredPhotoWeight = 0.0;
          vec4 measuredCoverage = vec4(0.0);
          if (photoUseCoverage) {
            measuredCoverage = texture2D(photoCoverage, vMapUv);
            measuredCoverage.a = clamp((measuredCoverage.a * 255.0 - 128.0) / 127.0, 0.0, 1.0);
          }
          float atlasBand = 0.0;
          float filteredDetail = 0.0;
          vec3 atlasLow = textureLod(map, vMapUv, photoLowLod(map)).rgb;
          if (photoNeedsDetail) {
            atlasBand = photoLogLuma(atlasColor) - photoLogLuma(atlasLow);
            float footprint = max(length(dFdx(vMapUv)), length(dFdy(vMapUv)));
            filteredDetail = 1.0 - smoothstep(0.5 * photoBandWidth, photoBandWidth, footprint);
          }
          ${samples}
        #endif`);
  }

  dispose() {
    this.disposed = true;
    this.textures.forEach((texture) => {
      texture.dispose();
    });
  }
}

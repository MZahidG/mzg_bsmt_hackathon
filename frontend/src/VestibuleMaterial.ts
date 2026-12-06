import * as THREE from "three";
import type { Model, NostrilFootprint, SurfacePoint } from "./types";

type Shader = Parameters<THREE.Material["onBeforeCompile"]>[0];
const segments = 16;

// Locate the moving mouth of the cavity in the same UV chart as the photo.
// Save material points so the shader's illumination follows every nose edit.
function ring(model: Model, opening: NostrilFootprint) {
  const center = new THREE.Vector2(...opening.center_uv);
  const [rx, ry] = opening.radii_reference_texels;
  const [[a, b], [c, d]] = opening.footprint_axes;
  const u = new THREE.Vector2(a * rx / 1023, -c * rx / 1023);
  const v = new THREE.Vector2(b * ry / 1023, -d * ry / 1023);
  const samples: SurfacePoint[] = [];
  const margin = Math.max(rx, ry) / 1023;
  const faces = model.faces.filter(face => face.some(i => {
    const [x, y] = model.uv[i];
    return Math.abs(x - center.x) < margin * 2 && Math.abs(y - center.y) < margin * 2;
  }));
  for (let k = 0; k < segments; k++) {
    const theta = 2 * Math.PI * k / segments;
    const point = center.clone().addScaledVector(u, Math.cos(theta)).addScaledVector(v, Math.sin(theta));
    for (const face of faces) {
      const [p, q, r] = face.map(i => model.uv[i]);
      if (point.x < Math.min(p[0], q[0], r[0]) - 1e-7 || point.x > Math.max(p[0], q[0], r[0]) + 1e-7 ||
          point.y < Math.min(p[1], q[1], r[1]) - 1e-7 || point.y > Math.max(p[1], q[1], r[1]) + 1e-7) continue;
      const ux = q[0] - p[0], uy = q[1] - p[1], vx = r[0] - p[0], vy = r[1] - p[1];
      const det = ux * vy - uy * vx;
      if (Math.abs(det) < 1e-12) continue;
      const x = point.x - p[0], y = point.y - p[1];
      const s = (x * vy - y * vx) / det, t = (ux * y - uy * x) / det;
      if (Math.min(s, t, 1 - s - t) < -1e-5) continue;
      samples.push({vertices: face, weights: [1 - s - t, s, t]});
      break;
    }
  }
  if (samples.length !== segments) return;
  const axis = new THREE.Vector3(...opening.modeling_axis);
  return { samples, center, u, v, axis };
}

export class VestibuleMaterial {
  private constructor(
    private mouths: NonNullable<ReturnType<typeof ring>>[],
    private mask: { value: THREE.Texture | null },
    private useMask: { value: boolean },
  ) {}
  private points: THREE.Vector3[] = [];
  private normals: THREE.Vector3[] = [];
  private widths: number[] = [];
  private winding: number[] = [];

  static create(model: Model, mask: { value: THREE.Texture | null }, useMask: { value: boolean }) {
    if ((model.meta.capture_fit?.version ?? 0) < 4) return;
    const mouths = Object.entries(model.meta.nostrils ?? {}).flatMap(([side, info]) => {
      if (model.meta.basal_texture?.vestibule_source?.[side] !== "modeled_lining" ||
          !info.center_uv || !info.radii_reference_texels || !info.footprint_axes || !info.modeling_axis) return [];
      const fitted = ring(model, info);
      return fitted ? [fitted] : [];
    });
    if (mouths.length) return new VestibuleMaterial(mouths, mask, useMask);
  }

  copy() { return new VestibuleMaterial(this.mouths, this.mask, this.useMask); }

  update(positions: Float32Array) {
    const p = new THREE.Vector3();
    this.mouths.forEach((mouth, side) => {
      const offset = segments * side;
      mouth.samples.forEach((sample, k) => {
        const target = this.points[offset + k] ??= new THREE.Vector3();
        target.set(0, 0, 0);
        sample.vertices.forEach((v, j) => target.addScaledVector(p.fromArray(positions, 3 * v), sample.weights[j]));
      });
      const a = this.points[offset].clone().sub(this.points[offset + segments / 2]).multiplyScalar(0.5);
      const b = this.points[offset + segments / 4].clone().sub(this.points[offset + 3 * segments / 4]).multiplyScalar(0.5);
      const n = this.normals[side] ??= new THREE.Vector3();
      n.crossVectors(a, b).normalize();
      this.winding[side] = n.dot(mouth.axis) < 0 ? -1 : 1;
      n.multiplyScalar(this.winding[side]);
      this.widths[side] = Math.max(0.5, Math.min(a.length(), b.length()));
    });
  }

  attach(shader: Shader) {
    const count = this.mouths.length;
    Object.assign(shader.uniforms, {
      mouthCenter: {value: this.mouths.map(m => m.center)}, mouthU: {value: this.mouths.map(m => m.u)},
      mouthV: {value: this.mouths.map(m => m.v)}, mouthPoints: {value: this.points},
      mouthNormal: {value: this.normals}, mouthWidth: {value: this.widths}, mouthWinding: {value: this.winding},
      liningMask: this.mask, useLiningMask: this.useMask,
    });
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec3 liningPoint; varying vec3 liningNormal;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nliningPoint=position; liningNormal=normal;");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>
        #ifdef USE_MAP
        varying vec3 liningPoint; varying vec3 liningNormal;
        uniform vec2 mouthCenter[${count}], mouthU[${count}], mouthV[${count}];
        uniform vec3 mouthPoints[${count * segments}], mouthNormal[${count}];
        uniform float mouthWidth[${count}], mouthWinding[${count}];
        uniform sampler2D liningMask;
        uniform bool useLiningMask;
        float tissueGrain(vec2 p) {
          vec2 cell=floor(p), t=fract(p); t=t*t*(3.0-2.0*t);
          vec4 h=fract(sin(dot(cell,vec2(23.3,75.7))+vec4(0.0,23.3,75.7,99.0))*3151.6);
          float detail=mix(mix(h.x,h.y,t.x),mix(h.z,h.w,t.x),t.y)-0.5;
          return detail*(1.0-smoothstep(0.25,1.0,max(length(dFdx(p)),length(dFdy(p)))));
        }
        #endif`)
      .replace("#include <opaque_fragment>", `#ifdef USE_MAP
        for(int side=0; side<${count}; side++){
          vec2 u=mouthU[side], v=mouthV[side], uv=vMapUv-mouthCenter[side];
          vec2 q=vec2(dot(uv,u)/dot(u,u), dot(uv,v)/dot(v,v));
          float radius=length(q);
          if(radius >= 1.025) continue;
          int first=side*${segments};
          vec3 mouthMiddle=0.5*(mouthPoints[first]+mouthPoints[first+${segments / 2}]);
          float depth=max(0.0, dot(mouthMiddle-liningPoint, mouthNormal[side]));
          // Irradiance through the moving polygon, evaluated at screen resolution.
          vec3 solidAngle=vec3(0.0);
          vec3 previous=normalize(mouthPoints[first+${segments - 1}]-liningPoint);
          for(int k=0; k<${segments}; k++){
            vec3 next=normalize(mouthPoints[first+k]-liningPoint);
            vec3 segment=cross(previous,next);
            float sine=length(segment);
            solidAngle+=segment*(atan(sine,clamp(dot(previous,next),-1.0,1.0))/max(sine,0.00001));
            previous=next;
          }
          vec3 normalLocal=normalize(liningNormal);
          float visible=clamp(mouthWinding[side]*dot(solidAngle,normalLocal)/6.2831853,0.0,1.0);
          float depthRatio=depth/mouthWidth[side];
          vec2 radial=q/max(radius,0.01);
          vec2 direction=u*radial.x+v*radial.y, tangent=v*radial.x-u*radial.y;
          vec2 donor=mouthCenter[side]+1.48*direction;
          vec3 skin=0.5*texture2DLodEXT(map, donor, 1.0).rgb+
                    0.25*(texture2DLodEXT(map,donor+0.35*tangent,1.0).rgb+
                          texture2DLodEXT(map,donor-0.35*tangent,1.0).rgb);
          // Albedo changes slowly around the wall; a sampled exterior shadow
          // must not turn into a painted radial spoke inside the mouth.
          vec2 center=mouthCenter[side];
          vec3 pigment=0.25*(textureLod(map,center+1.55*u,1.2).rgb+textureLod(map,center-1.55*u,1.2).rgb+
                             textureLod(map,center+1.55*v,1.2).rgb+textureLod(map,center-1.55*v,1.2).rgb);
          skin=mix(pigment,skin,0.22*smoothstep(0.2,1.0,radius));
          // Light falls off into the cavity but never to a painted black hole.
          float light=0.045+0.70*visible*exp(-1.25*depthRatio);
          float pores=0.065*tissueGrain(q*34.0)+0.032*tissueGrain(q*76.0);
          vec3 lining=skin*vec3(1.0,0.83,0.77)*light*(1.0+pores);
          float blend=1.0-smoothstep(0.62,1.025,radius);
          if(useLiningMask) blend*=texture2D(liningMask,vMapUv).r;
          #ifdef HAS_PHOTO_CONFIDENCE
            blend*=1.0-clamp(measuredPhotoWeight,0.0,1.0);
          #endif
          outgoingLight=mix(outgoingLight,lining,blend);
        }
        #endif
        #include <opaque_fragment>`);
  }
}

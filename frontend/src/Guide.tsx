import { useEffect, useRef } from "react";
import geometry from "./guide.json";
import { ScanFace, Focus } from "lucide-react";
import type { CameraName } from "./types";
import { cameraAngles, cameraNames, requiredSlots } from "./types";

const YAW: Partial<Record<CameraName, number>> = {
  right45: 0.68,
  left45: -0.68,
  right90: 1.45,
  left90: -1.45,
};

// Capture instruction illustration derived from Google's Apache-2.0 canonical face mesh.
export default function Guide({
  angle,
  setAngle,
  slots = requiredSlots,
}: {
  angle: CameraName;
  setAngle: (v: CameraName) => void;
  slots?: CameraName[];
}) {
  const ref = useRef<HTMLCanvasElement>(null),
    lastYaw = useRef(0.54);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    let frame = 0;
    const target = YAW[angle] ?? 0;
    const draw = () => {
      const { width: w, height: h } = c.getBoundingClientRect(),
        ratio = Math.min(2, devicePixelRatio);
      c.width = Math.round(w * ratio);
      c.height = Math.round(h * ratio);
      const ctx = c.getContext("2d");
      if (!ctx || w <= 0 || h <= 0) return;
      ctx.scale(ratio, ratio);
      ctx.clearRect(0, 0, w, h);
      const delta = target - lastYaw.current;
      lastYaw.current += delta * 0.11;
      const yaw = lastYaw.current,
        scale = Math.min(w / 23, h / 19),
        cx = w * 0.5,
        cy = h * 0.51;
      const cs = Math.cos(yaw),
        sn = Math.sin(yaw),
        tilt = -0.055,
        ct = Math.cos(tilt),
        st = Math.sin(tilt);
      const pts = geometry.vertices.map(([x, y, z]) => {
        const xx = x * cs + z * sn,
          zz = z * cs - x * sn,
          yy = y * ct - zz * st;
        return [
          cx + (xx - 2.6 * sn) * scale,
          cy - (yy + 0.05) * scale,
          zz * ct + y * st,
        ];
      });
      const grad = ctx.createRadialGradient(
        cx,
        cy,
        0,
        cx,
        cy,
        Math.max(w, h) * 0.64,
      );
      grad.addColorStop(0, "rgba(29,106,104,.23)");
      grad.addColorStop(1, "rgba(14,32,39,0)");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);
      const minY = Math.min(...pts.map((p) => p[1])),
        maxY = Math.max(...pts.map((p) => p[1])),
        minX = Math.min(...pts.map((p) => p[0])),
        maxX = Math.max(...pts.map((p) => p[0]));
      ctx.strokeStyle = "rgba(138,179,177,.18)";
      ctx.setLineDash([2, 6]);
      ctx.beginPath();
      ctx.moveTo(cx, 0);
      ctx.lineTo(cx, h);
      ctx.moveTo(0, cy);
      ctx.lineTo(w, cy);
      ctx.stroke();
      ctx.setLineDash([]);
      const ordered = geometry.faces
        .map((face) => ({ face, z: face.reduce((s, i) => s + pts[i][2], 0) }))
        .sort((a, b) => a.z - b.z);
      for (const {
        face: [a, b, d],
      } of ordered) {
        const p = pts[a],
          q = pts[b],
          r = pts[d];
        const nz =
          (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
        if (nz > 0) continue;
        const z = (p[2] + q[2] + r[2]) / 3,
          base = Math.max(0, Math.min(1, (z + 2) / 10));
        ctx.beginPath();
        ctx.moveTo(p[0], p[1]);
        ctx.lineTo(q[0], q[1]);
        ctx.lineTo(r[0], r[1]);
        ctx.closePath();
        ctx.fillStyle =
          "rgb(" +
          Math.round(19 + base * 16) +
          "," +
          Math.round(42 + base * 32) +
          "," +
          Math.round(48 + base * 28) +
          ")";
        ctx.fill();
        ctx.strokeStyle = "rgba(145,229,208," + (0.15 + base * 0.36) + ")";
        ctx.lineWidth = 0.68;
        ctx.stroke();
      }
      const pads = 11,
        corner = 10;
      ctx.strokeStyle = "rgba(133,200,185,.67)";
      ctx.lineWidth = 1;
      for (const [x, sx] of [
        [minX - pads, 1],
        [maxX + pads, -1],
      ])
        for (const [y, sy] of [
          [minY - pads, 1],
          [maxY + pads, -1],
        ]) {
          ctx.beginPath();
          ctx.moveTo(x + sx * corner, y);
          ctx.lineTo(x, y);
          ctx.lineTo(x, y + sy * corner);
          ctx.stroke();
        }
      if (Math.abs(delta) > 0.002) frame = requestAnimationFrame(draw);
    };
    const render = () => {
      cancelAnimationFrame(frame);
      draw();
    };
    const ob = new ResizeObserver(render);
    ob.observe(c);
    render();
    return () => {
      ob.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [angle]);
  return (
    <section className="guide panel">
      <div className="panel-title">
        <div className="eyebrow">
          <ScanFace size={15} /> ÇEKİM KILAVUZU
        </div>
        <span className="micro">REFERANS AĞ</span>
      </div>
      <div className="guide-visual">
        <canvas
          ref={ref}
          aria-label={
            cameraNames[angle] +
            " çekim açısını gösteren standart referans yüz ağı"
          }
        />
        <div className="guide-hud">
          <Focus size={13} /> {cameraAngles[angle]}
        </div>
        <span className="axis-hud">
          Y ↑<br />Z ⊙　X →
        </span>
      </div>
      <div className="guide-bottom">
        <h2>{cameraNames[angle]} görünüm</h2>
        <p>
          {angle === "front"
            ? "Kamerayı göz hizasında tutun ve doğrudan objektife bakın."
            : angle === "right45"
              ? "Yüzün sağ tarafını gösterecek biçimde kamerayı yaklaşık 45° yana alın."
              : angle === "left45"
                ? "Yüzün sol tarafını gösterecek biçimde kamerayı yaklaşık 45° yana alın."
                : "Kamerayı göz hizasında tam yana (90°) alın. Kulak, ense ve boyun kadrajda kalsın."}{" "}
          İfadeniz nötr kalsın. Alnınızı açık bırakın, gözlüğünüzü çıkarın
          ve yüzü eşit aydınlatın.
        </p>
        <div className="angle-tabs">
          {slots.map((s) => (
            <button
              type="button"
              key={s}
              className={s === angle ? "active" : ""}
              onClick={() => setAngle(s)}
            >
              {cameraNames[s]} <small>{cameraAngles[s]}</small>
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}

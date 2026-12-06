"""Controlled capture perturbations. Photo transforms are not independent phones or participants."""

import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from preprocessing.vision import _analyze_rgb


def main():
    root = Path("runtime/london")
    rows = []
    for person in ["001", "083", "173"]:
        rgb = np.array(Image.open(root / person / "front.jpg").convert("RGB"))
        tests = {
            "baseline": rgb,
            "light_x0.75": (rgb * 0.75).astype("uint8"),
            "low_light_x0.07": (rgb * 0.07).astype("uint8"),
            "overexposed": np.uint8(np.clip(rgb.astype(float) * 1.5 + 140, 0, 255)),
            "mobile_resize_640px": cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_AREA),
            "low_resolution_160px": cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_AREA),
            "defocus_sigma_28px": cv2.GaussianBlur(rgb, (0, 0), 28),
        }
        for condition, image in tests.items():
            obs = _analyze_rgb(image, "front")
            rows.append(
                dict(
                    person=person,
                    condition=condition,
                    accepted=obs.ok,
                    reasons=obs.errors,
                    warnings=obs.warnings,
                    face_count=obs.metrics.get("faces", 0),
                )
            )
    Path("benchmarks/capture_stress.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    )
    print({key: sum(a["accepted"] for a in rows if a["condition"] == key) for key in tests})


if __name__ == "__main__":
    main()

"""Shared, image-only latch baseline for recorded or Isaac RGB-D frame dicts.

This estimates image keypoints, not a metric robot target or joint angle.
Templates must come from training episodes. Missing/ambiguous matches reject.
"""

import json
from dataclasses import dataclass

import cv2
import numpy as np

from .perception import PerceptionError


def features(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return gray, cv2.Canny(gray, 35, 100)


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    area = lambda q: max(0, q[2] - q[0]) * max(0, q[3] - q[1])
    return float(intersection / max(1e-9, area(a) + area(b) - intersection))


@dataclass
class ImageLatchEstimate:
    bbox: list
    points: dict
    score: float
    margin: float
    template_key: str

    def report(self):
        return vars(self).copy()


class LatchImageDetector:
    def __init__(self, templates, *, min_score=.55, min_margin=.04, scales=(.85, 1., 1.15)):
        if not templates:
            raise ValueError("mark at least one visible training frame as a template")
        if (not np.isfinite([min_score, min_margin, *scales]).all()
                or not -1 <= min_score <= 1 or min_margin < 0
                or not scales or min(scales) <= 0):
            raise ValueError("invalid template thresholds/scales")
        self.templates = templates
        self.min_score, self.min_margin, self.scales = min_score, min_margin, scales

    @classmethod
    def from_examples(cls, examples, **options):
        templates = []
        for key, frame, label in examples:
            bbox = np.asarray(label["bbox"], float)
            height, width = frame["color"].shape[:2]
            if (bbox.shape != (4,) or not np.isfinite(bbox).all()
                    or not 0 <= bbox[0] < bbox[2] <= width
                    or not 0 <= bbox[1] < bbox[3] <= height):
                raise ValueError(f"invalid template box: {key}")
            x0, y0 = np.floor(bbox[:2]).astype(int)
            x1, y1 = np.ceil(bbox[2:]).astype(int)
            crop = frame["color"][y0:y1, x0:x1].copy()
            if min(crop.shape[:2]) < 8:
                raise ValueError(f"template {key} is too small (minimum 8 pixels per side)")
            gray, edges = features(crop)
            if gray.std() < 3 or np.count_nonzero(edges) < 8:
                raise ValueError(f"template {key} has insufficient texture/edges")
            normalized = {name: ((np.asarray(p) - [x0, y0]) / [x1-x0, y1-y0]).tolist()
                          for name, p in label["points"].items()
                          if name in ("pivot", "contact") and p is not None}
            if "contact" not in normalized:
                raise ValueError(f"template {key} needs the latch contact point")
            templates.append(dict(key=key, crop=crop, points=normalized))
        return cls(templates, **options)

    def save(self, path):
        meta = dict(version=1, min_score=self.min_score, min_margin=self.min_margin,
                    scales=list(self.scales), templates=[
                        {"key": t["key"], "points": t["points"]} for t in self.templates
                    ])
        np.savez_compressed(path, meta=json.dumps(meta), **{
            f"crop_{i}": t["crop"] for i, t in enumerate(self.templates)
        })

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            meta = json.loads(str(arrays["meta"].item()))
            if meta.get("version") != 1:
                raise ValueError("unsupported latch template model")
            templates = [dict(t, crop=arrays[f"crop_{i}"].copy())
                         for i, t in enumerate(meta["templates"])]
        return cls(templates, min_score=meta["min_score"], min_margin=meta["min_margin"],
                   scales=meta["scales"])

    def detect(self, frame, *, search_roi=None):
        rgb = frame["color"]
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("expected RGB uint8 frame")
        height, width = rgb.shape[:2]
        roi = search_roi if search_roi is not None else [0, 0, width, height]
        x0, y0, x1, y1 = map(int, roi)
        if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
            raise ValueError("invalid operational search ROI")
        gray, edges = features(rgb[y0:y1, x0:x1])
        candidates = []
        for template in self.templates:
            for scale in self.scales:
                crop = cv2.resize(template["crop"], None, fx=scale, fy=scale)
                h, w = crop.shape[:2]
                if h > gray.shape[0] or w > gray.shape[1] or min(h, w) < 8:
                    continue
                tg, te = features(crop)
                scores = (.4 * cv2.matchTemplate(gray, tg, cv2.TM_CCOEFF_NORMED)
                          + .6 * cv2.matchTemplate(edges, te, cv2.TM_CCOEFF_NORMED))
                scores[~np.isfinite(scores)] = -1
                # Spatially separated peaks retain alternatives for ambiguity rejection.
                for _ in range(3):
                    _, score, _, (u, v) = cv2.minMaxLoc(scores)
                    box = [x0 + u, y0 + v, x0 + u + w, y0 + v + h]
                    points = {name: [float(box[0] + p[0]*w), float(box[1] + p[1]*h)]
                              for name, p in template["points"].items()}
                    candidates.append((float(score), box, points, template["key"]))
                    scores[max(0, v-h//2):v+h//2+1, max(0, u-w//2):u+w//2+1] = -1
        if not candidates:
            raise PerceptionError("no template fits this image/search region")
        candidates.sort(key=lambda c: c[0], reverse=True)
        best = candidates[0]
        alternative = next((c for c in candidates[1:] if iou(c[1], best[1]) < .2), None)
        margin = best[0] - alternative[0] if alternative else 1.
        if best[0] < self.min_score:
            raise PerceptionError(f"latch match below threshold: {best[0]:.3f}")
        if margin < self.min_margin:
            raise PerceptionError(f"ambiguous latch match (margin {margin:.3f})")
        return ImageLatchEstimate(best[1], best[2], best[0], float(margin), best[3])

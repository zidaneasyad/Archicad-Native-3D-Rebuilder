"""One answer to "which hole will Archicad cut": the judge scores it, the Writer builds it (GAPS 40)."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

ROUND = 0.985           # 4 pi area / perimeter^2: a circle has 1, an octagon 0.948, a square 0.785


def cut(square, dense=None):
    """Opening for a plan hole. square: its loop with sharp corners; dense: its true outline, arcs sampled."""
    P = np.asarray(square if dense is None else dense, float)[:, :2]
    g = Polygon(P)
    x0, y0, x1, y1 = g.bounds
    if 4 * np.pi * g.area > ROUND * g.length ** 2 and min(x1 - x0, y1 - y0) > 0.97 * max(x1 - x0, y1 - y0):
        t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        r = (x1 - x0 + y1 - y0) / 4
        loop = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) + r * np.c_[np.cos(t), np.sin(t)]
        return {"loop": loop.tolist(), "rect": False, "round": True}
    sq = np.asarray(square, float)[:, :2]
    s = Polygon(sq)
    return {"loop": sq.tolist(), "rect": s.area / max(s.minimum_rotated_rectangle.area, 1e-12) > 0.98, "round": False}


def size(o):
    """(centre, width, height) of the Opening element: a circle, or the box round the loop."""
    x0, y0, x1, y1 = Polygon(o["loop"]).bounds
    return ((x0 + x1) / 2, (y0 + y1) / 2), float(x1 - x0), float(y1 - y0)


def built(o):
    """The outline that Opening really cuts."""
    if o.get("round"):
        return np.asarray(o["loop"], float)[:, :2]
    (x, y), w, h = size(o)
    return np.array([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2), (x - w / 2, y + h / 2)])

"""Reuse a detected line's reading while its pixels stay the same, so static text is not re-read.

Recognition sees only the pixels inside a line's box, so the same pixels in the same box
read the same. A full scan finds the same HUD and menu lines on every pass, and reading
them is most of its cost (about 5 ms per line on CUDA, 4 lines per batch). The detector's
boxes jitter by a pixel or two between passes and captured pixels carry small noise
(video compression, a translucent panel over a slowly changing scene), so a line is
recalled when a box lies within ``_JITTER`` of one read on the previous pass and the
pixels in that remembered box differ from the remembered ones by at most ``_CELL_LIMIT``
grey levels averaged over every glyph-sized cell. One changed glyph moves its cell's
average far past that limit, so it is read again. A recalled line keeps the pixels it was
read from, so slow change (text fading in) adds up until it is read again. Only the
previous pass's lines are kept, per scanned image size (a full frame and a few partial
scan areas).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

_JITTER = 2
_CELL_LIMIT = 6.0
"""Largest mean grey difference over any glyph-sized cell of a line still read as before."""
_MAX_LINES = 256
_MAX_SIZES = 4

Box = tuple[int, int, int, int]
"""Detector box as x1, y1, x2, y2 in the scanned image."""


@dataclass(frozen=True, slots=True)
class RememberedLine:
    """A line's box, the pixels it was read from and its reading, in Meiki's raw form."""

    box: Box
    pixels: np.ndarray
    reading: dict[str, Any]


def _crop(gray: np.ndarray, box: Box) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    if x1 < 0 or y1 < 0 or x2 > gray.shape[1] or y2 > gray.shape[0] or x2 <= x1 or y2 <= y1:
        return None
    return gray[y1:y2, x1:x2]


def unchanged(old: np.ndarray, new: np.ndarray) -> bool:
    """Whether every glyph-sized cell of ``new`` is within ``_CELL_LIMIT`` of ``old``."""
    if old.shape != new.shape:
        return False
    height, width = old.shape
    cell = max(4, min(height, width) // 2)
    difference = cv2.absdiff(old, new)
    cells = cv2.resize(
        difference,
        (max(1, -(-width // cell)), max(1, -(-height // cell))),
        interpolation=cv2.INTER_AREA,
    )
    return float(cells.max()) <= _CELL_LIMIT


class LineMemory:
    """The previous scan's line readings, owned by one recognizer on its worker."""

    def __init__(self) -> None:
        self._passes: OrderedDict[tuple[int, ...], tuple[RememberedLine, ...]] = OrderedDict()

    def recall(self, gray: np.ndarray, box: Box) -> RememberedLine | None:
        """The remembered line for a detected ``box`` whose pixels are unchanged."""
        x1, y1, x2, y2 = box
        for line in self._passes.get(gray.shape, ()):
            a1, b1, a2, b2 = line.box
            if (
                abs(a1 - x1) <= _JITTER
                and abs(b1 - y1) <= _JITTER
                and abs(a2 - x2) <= _JITTER
                and abs(b2 - y2) <= _JITTER
            ):
                pixels = _crop(gray, line.box)
                if pixels is not None and unchanged(line.pixels, pixels):
                    return line
        return None

    def keep(
        self,
        gray: np.ndarray,
        read: list[tuple[Box, dict[str, Any]]],
        recalled: list[RememberedLine],
    ) -> None:
        """Remember exactly this pass's lines, replacing the previous pass of this size."""
        kept = recalled[:_MAX_LINES]
        for box, reading in read[: _MAX_LINES - len(kept)]:
            pixels = _crop(gray, box)
            if pixels is not None:
                kept.append(RememberedLine(box, pixels.copy(), reading))
        self._passes[gray.shape] = tuple(kept)
        self._passes.move_to_end(gray.shape)
        while len(self._passes) > _MAX_SIZES:
            self._passes.popitem(last=False)

    def clear(self) -> None:
        self._passes.clear()

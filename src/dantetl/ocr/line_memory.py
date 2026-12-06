"""Reuse a detected line's reading while its pixels stay the same, so static text is not re-read.

Compare the recognizer's color input with the pixels from the last actual reading.
Include the margin where a jittering detector box can expose new ink.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

_JITTER = 2
_NOISE_LIMIT = 6
_MAX_LINES = 256
_MAX_SIZES = 4
_BYTES_PER_SIZE = 8 * 1024 * 1024

Box = tuple[int, int, int, int]
"""Detector box as x1, y1, x2, y2 in the scanned image."""


@dataclass(frozen=True, slots=True)
class RememberedLine:
    """A line's box, the pixels it was read from and its reading, in Meiki's raw form."""

    box: Box
    pixels: np.ndarray
    reading: dict[str, Any]


def _crop(image: np.ndarray, box: Box) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    height, width = image.shape[:2]
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
        return None
    return image[max(0, y1 - _JITTER) : y2 + _JITTER, max(0, x1 - _JITTER) : x2 + _JITTER]


class LineMemory:
    """The previous scan's line readings, owned by one recognizer on its worker."""

    def __init__(self) -> None:
        self._passes: OrderedDict[tuple[int, ...], tuple[RememberedLine, ...]] = OrderedDict()

    def recall(self, image: np.ndarray, box: Box) -> RememberedLine | None:
        """The remembered line for a detected ``box`` whose pixels are unchanged."""
        x1, y1, x2, y2 = box
        for line in self._passes.get(image.shape, ()):
            a1, b1, a2, b2 = line.box
            if (
                abs(a1 - x1) <= _JITTER
                and abs(b1 - y1) <= _JITTER
                and abs(a2 - x2) <= _JITTER
                and abs(b2 - y2) <= _JITTER
                and (y2 - y1 > x2 - x1) == (b2 - b1 > a2 - a1)
            ):
                pixels = _crop(image, line.box)
                if (
                    pixels is not None
                    and cv2.norm(line.pixels, pixels, cv2.NORM_INF) <= _NOISE_LIMIT
                ):
                    return line
        return None

    def keep(
        self,
        image: np.ndarray,
        read: list[tuple[Box, dict[str, Any]]],
        recalled: list[RememberedLine],
    ) -> None:
        """Remember exactly this pass's lines, replacing the previous pass of this size."""
        kept = recalled[:_MAX_LINES]
        remaining = _BYTES_PER_SIZE - sum(line.pixels.nbytes for line in kept)
        for box, reading in read[: _MAX_LINES - len(kept)]:
            pixels = _crop(image, box)
            if pixels is not None and pixels.nbytes <= remaining:
                kept.append(RememberedLine(box, pixels.copy(), reading))
                remaining -= pixels.nbytes
        self._passes[image.shape] = tuple(kept)
        self._passes.move_to_end(image.shape)
        while len(self._passes) > _MAX_SIZES:
            self._passes.popitem(last=False)

    def clear(self) -> None:
        self._passes.clear()

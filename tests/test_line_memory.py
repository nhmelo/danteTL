"""Static lines are recalled from the previous scan; any changed glyph is read again."""

import cv2
import numpy as np

from dantetl.ocr.line_memory import LineMemory

READING = {"text": "耕作派遣中", "chars": [], "is_vertical": False}


def scene(text: str = "ABCDEFGH", noise: int = 0, seed: int = 0) -> np.ndarray:
    image = np.full((200, 600), 40, np.uint8)
    cv2.putText(image, text, (100, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 230, 3)
    if noise:
        jitter = np.random.default_rng(seed).integers(-noise, noise + 1, image.shape)
        image = np.clip(image.astype(int) + jitter, 0, 255).astype(np.uint8)
    return image


BOX = (95, 85, 330, 130)


def test_the_same_line_with_capture_noise_and_box_jitter_is_recalled() -> None:
    memory = LineMemory()
    memory.keep(scene(), [(BOX, READING)], [])
    line = memory.recall(scene(noise=4, seed=1), (96, 84, 331, 131))
    assert line is not None and line.box == BOX and line.reading == READING


def test_one_changed_glyph_or_a_moved_box_is_read_again() -> None:
    memory = LineMemory()
    memory.keep(scene(), [(BOX, READING)], [])
    assert memory.recall(scene("ABCDEFGK"), BOX) is None
    assert memory.recall(scene(), (BOX[0] + 8, *BOX[1:])) is None


def test_small_punctuation_or_color_changes_in_the_jitter_margin_are_read_again() -> None:
    memory = LineMemory()
    before = cv2.cvtColor(scene(), cv2.COLOR_GRAY2BGR)
    memory.keep(before, [(BOX, READING)], [])
    decimal = before.copy()
    decimal[115:118, 320:323] = 230
    assert memory.recall(decimal, BOX) is None

    # This ink has the same grayscale value as the background, just outside the original box.
    colored = before.copy()
    colored[110:118, BOX[2]] = (0, 0, 134)
    assert memory.recall(colored, (*BOX[:2], BOX[2] + 1, BOX[3])) is None


def test_slow_change_adds_up_against_the_pixels_that_were_read() -> None:
    memory = LineMemory()
    first = scene()
    memory.keep(first, [(BOX, READING)], [])
    recalled = 0
    for step in range(1, 30):
        image = np.clip(first.astype(int) + step, 0, 255).astype(np.uint8)  # Fading in.
        line = memory.recall(image, BOX)
        if line is None:
            break
        recalled += 1
        memory.keep(image, [], [line])
    assert 0 < recalled < 10


def test_only_the_last_scan_of_each_size_is_remembered() -> None:
    memory = LineMemory()
    memory.keep(scene(), [(BOX, READING)], [])
    assert memory.recall(scene()[:150], BOX) is None
    memory.keep(scene(), [], [])
    assert memory.recall(scene(), BOX) is None

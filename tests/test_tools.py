import numpy as np
import pytest

from backend.models import Grounding, LocatedRegion
from backend.tools.grounding import choose_region, to_pixels
from backend.tools.image_processing import adjust_brightness, adjust_saturation, crop_image
from backend.tools.mask import (create_mask_from_bbox, crop_region, dilate_mask, erode_mask,
                                expand_mask, feather_mask, merge_masks, shrink_mask, visualize_mask)


def region(box, space="pixels", confidence=1):
    return LocatedRegion(bbox=box, coordinate_space=space, label="目标", confidence=confidence)


@pytest.mark.parametrize(("space", "box"), [("normalized_1", (1, 1, 0.25, -0.5)),
                                             ("normalized_999", (999, 999, 249.75, -499.5)),
                                             ("normalized_1000", (1000, 1000, 250, -500))])
def test_convert_reversed_and_out_of_bounds(space, box):
    assert to_pixels(region(box, space), 200, 100) == (50, 0, 200, 100)
    with pytest.raises(ValueError):
        to_pixels(region((500, 600, 700, 800)), 200, 100)


@pytest.mark.parametrize("regions", [[], [region((0, 0, 30, 50), confidence=.3)],
                                    [region((0, 0, 30, 50)), region((0, 0, 40, 50))]])
def test_grounding_refuses_to_guess(regions):
    result = Grounding(candidates=regions, ambiguous=False, reason="")
    actual, reason = choose_region(result, 100, 100, .65)
    assert actual is None and reason


def test_mask_math_and_crop():
    image = np.full((20, 30, 3), 120, np.uint8)
    mask = create_mask_from_bbox(30, 20, (5, 5, 14, 14))
    assert mask.shape == (20, 30) and mask.sum() == 81 * 255
    assert np.array_equal(expand_mask(mask, 1), dilate_mask(mask, 1))
    assert np.array_equal(shrink_mask(mask, 1), erode_mask(mask, 1))
    assert dilate_mask(mask, 1).sum() == 121 * 255
    assert erode_mask(mask, 1).sum() == 49 * 255
    assert 0 < feather_mask(mask, 1)[4, 5] < 255
    assert np.array_equal(merge_masks(mask, erode_mask(mask, 1)), mask)
    assert np.array_equal(visualize_mask(image, mask)[0, 0], image[0, 0])
    assert crop_region(image, (5, 5, 14, 14)).shape == (9, 9, 3)
    with pytest.raises(ValueError):
        create_mask_from_bbox(30, 20, (0, 0, 40, 10))


def test_cpu_edits():
    rgb = np.array([[[40, 80, 140]] * 10] * 10, np.uint8)
    assert adjust_brightness(rgb, 0.5)[0, 0].tolist() == [60, 120, 210]
    grey = adjust_saturation(rgb, -1)
    assert grey[0, 0].tolist() == [140, 140, 140]
    assert crop_image(rgb, (0, 0, 0.5, 0.5)).shape == (5, 5, 3)

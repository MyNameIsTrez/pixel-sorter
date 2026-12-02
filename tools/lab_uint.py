# Verifies that storing CIELAB as unsigned integers loses no information for any of the 256**3 RGB colors.
# This justifies `precision_compensation` in tools/rgb2lab.py and tools/lab2rgb.py: 82 is the lowest value that works.

import numpy as np
from skimage import color

# "The L* values range from 0 to 100; the a* and b* values range from -128 to 127."
# https://scikit-image.org/docs/stable/api/skimage.color.html#skimage.color.lab2rgb
SIGNED_TO_UNSIGNED = 128

# Unsigned integer precision loss compensation multiplier
# 82 is the lowest integer value that works
PRECISION_COMPENSATION = 82


def round_trip_is_lossless(precision_compensation):
    r, g = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    rg = np.stack([r, g], axis=-1).reshape(-1, 2)

    # One slice of blue at a time, to keep memory usage low
    for b in range(256):
        rgb = np.column_stack([rg, np.full(len(rg), b)]).astype(np.float32)

        lab = color.rgb2lab((rgb / 255).reshape(1, -1, 3))
        lab = np.round((lab + SIGNED_TO_UNSIGNED) * precision_compensation)
        lab = lab.astype(np.uint16).astype(np.float32)
        lab = lab / precision_compensation - SIGNED_TO_UNSIGNED

        round_tripped = np.round(color.lab2rgb(lab) * 255).reshape(-1, 3)

        if not (round_tripped == rgb).all():
            return False

    return True


def main():
    print(f"Checking {PRECISION_COMPENSATION}")
    assert round_trip_is_lossless(
        PRECISION_COMPENSATION
    ), f"❌ {PRECISION_COMPENSATION} loses information!"

    print(f"Checking {PRECISION_COMPENSATION - 1}")
    assert not round_trip_is_lossless(
        PRECISION_COMPENSATION - 1
    ), f"❌ {PRECISION_COMPENSATION - 1} is lossless, so {PRECISION_COMPENSATION} isn't the lowest!"

    print(f"🎉 {PRECISION_COMPENSATION} is the lowest lossless value!")


if __name__ == "__main__":
    main()

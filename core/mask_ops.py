"""Binary mask operations shared by CPU and CUDA detector repair."""


def square_dilation(bright, radius: int):
    """Dilate a 2-D NumPy or CuPy mask without wrapping across detector edges.

    Each axis starts with coverage [-reach, reach]. OR the previous mask with
    two shifted copies. Limit shifts to reach + 1 so that even a source on the
    boundary can reach every offset without a step outside the detector.
    This requires logarithmic passes and constant scratch space.
    """
    for axis, length in enumerate(bright.shape):
        limit = min(radius, length - 1)
        reach = 0
        while reach < limit:
            step = min(reach + 1, limit - reach)
            expanded = bright.copy()
            if axis == 0:
                expanded[step:] |= bright[:-step]
                expanded[:-step] |= bright[step:]
            else:
                expanded[:, step:] |= bright[:, :-step]
                expanded[:, :-step] |= bright[:, step:]
            bright = expanded
            reach += step
    return bright

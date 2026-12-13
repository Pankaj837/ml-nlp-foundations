"""Q1: basic NumPy matrix operations and a clockwise boundary traversal."""

import numpy as np


def matrix_summary(arr):
    """Return shape, total, row sums, column sums and transpose of a 2-D array."""
    return {
        "shape": arr.shape,
        "total": arr.sum(),
        "row_sums": arr.sum(axis=1),
        "col_sums": arr.sum(axis=0),
        "transpose": arr.T,
    }


def boundary_clockwise(arr):
    """Return the outer ring of a 2-D array in clockwise order, starting at the top-left element.

    A single row or a single column is its own boundary, so it is returned as is.
    """
    arr = np.asarray(arr)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("expected a non-empty 2-D array")
    rows, cols = arr.shape
    if rows == 1:
        return arr[0, :].copy()
    if cols == 1:
        return arr[:, 0].copy()
    top = arr[0, :]                      # left to right
    right = arr[1:rows - 1, cols - 1]    # down the right edge, corners excluded
    bottom = arr[rows - 1, ::-1]         # right to left
    left = arr[rows - 2:0:-1, 0]         # up the left edge, corners excluded
    # The middle slices are empty when rows == 2 but keep the array's dtype, so ints stay ints.
    return np.concatenate((top, right, bottom, left))


def main():
    arr = np.arange(1, 17).reshape(4, 4)
    info = matrix_summary(arr)
    print("Matrix:")
    print(arr)
    print("\nShape:", info["shape"])
    print("Total sum:", info["total"])
    print("Row sums:", info["row_sums"])
    print("Column sums:", info["col_sums"])
    print("Transpose:")
    print(info["transpose"])
    print("Boundary elements in clockwise order:")
    print(boundary_clockwise(arr))


if __name__ == "__main__":
    main()

"""Q2: sort random floats, then rearrange them as min, max, 2nd min, 2nd max, ..."""

import numpy as np


def alternate_sort(values):
    """Return the values ordered smallest, largest, 2nd smallest, 2nd largest, and so on."""
    sorted_arr = np.sort(np.asarray(values))
    alternate = []
    i, j = 0, len(sorted_arr) - 1
    while i <= j:
        alternate.append(sorted_arr[i])
        if i != j:
            alternate.append(sorted_arr[j])
        i += 1
        j -= 1
    return np.array(alternate, dtype=sorted_arr.dtype)


def main(seed=0, n=10):
    rng = np.random.default_rng(seed)
    arr = np.round(rng.uniform(0, 100, n), 2)
    print("Original array of floats:")
    print(arr)
    print("\nSorted array (ascending):")
    print(np.sort(arr))
    print("Alternate sorted array (min, max, ...):")
    print(alternate_sort(arr))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
DataLoader.py

Provides simple functions to load the dataset as a numeric array.
Uses `read_numeric_file` from `ReadDateFromFile.py` and converts to `numpy.ndarray` when available.
"""

from pathlib import Path
from typing import List, Union, Optional
import sys

try:
    from ReadDateFromFile import read_numeric_file
except Exception as e:
    read_numeric_file = None


def load_data(file: Optional[Union[str, Path]] = None, delimiter: str = ',', as_numpy: bool = True):
    """Load data and return either a list of lists or a numpy array.

    - If `file` is None, defaults to `Cleaned_gender.csv` in the same folder.
    - Uses `read_numeric_file` from `ReadDateFromFile.py` (must be in same directory).
    - If `as_numpy` and `numpy` is available, returns `numpy.ndarray`.
    """
    if file is None:
        file = Path(__file__).parent / 'Cleaned_gender.csv'
    else:
        file = Path(file)

    if read_numeric_file is None:
        raise ImportError('read_numeric_file not available. Ensure ReadDateFromFile.py exists and defines read_numeric_file.')

    data = read_numeric_file(file, delimiter=delimiter, skip_header_auto=True)

    if as_numpy:
        try:
            import numpy as np
            return np.array(data, dtype=float)
        except Exception:
            return data

    return data


def get_data_shape(file: Optional[Union[str, Path]] = None) -> Union[tuple, None]:
    d = load_data(file, as_numpy=True)
    try:
        return d.shape
    except Exception:
        return (len(d), len(d[0]) if d else 0)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='DataLoader: load dataset and print shape')
    parser.add_argument('file', nargs='?', default=None, help='input file (default: Cleaned_gender.csv)')
    parser.add_argument('--delim', default=',', help='delimiter (default ",")')
    parser.add_argument('--no-npy', action='store_true', help='return Python list instead of numpy array')
    args = parser.parse_args()

    try:
        arr = load_data(args.file, delimiter=args.delim, as_numpy=not args.no_npy)
    except Exception as e:
        print(f'Error loading data: {e}', file=sys.stderr)
        sys.exit(1)

    try:
        print('Loaded data shape:', getattr(arr, 'shape', (len(arr), len(arr[0]) if arr else 0)))
    except Exception:
        print('Loaded data, unable to determine shape')

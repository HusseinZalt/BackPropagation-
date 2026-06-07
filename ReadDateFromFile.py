#!/usr/bin/env python3
"""
ReadDateFromFile.py

Reads Cleaned_gender.csv and prints a sample of rows.
"""

from pathlib import Path
import csv
import sys
from typing import List, Union


def read_numeric_file(file_path: Union[str, Path], delimiter=',', skip_header_auto: bool = True) -> List[List[float]]:
	"""Read a delimiter-separated file and convert values to floats.

	- Numeric strings -> float
	- 'Male' -> 1.0, 'Female' -> 0.0 (case-insensitive)
	- Raises ValueError for any token that can't be handled
	Returns list of rows, each row is list of floats.
	"""
	p = Path(file_path)
	if not p.exists():
		raise FileNotFoundError(f"File not found: {p}")

	rows: List[List[float]] = []
	header_checked = False
	with p.open(encoding='utf-8') as f:
		for lineno, line in enumerate(f, start=1):
			line = line.strip()
			if not line:
				continue
			parts = line.split(delimiter)
			values: List[float] = [0.0] * len(parts)
			skip_line = False
			for i, tok in enumerate(parts):
				tok = tok.strip()
				if tok == '':
					# treat empty token as error unless it's a header and we're allowed to skip
					if skip_header_auto and not header_checked:
						skip_line = True
						break
					raise ValueError(f"Empty token at line {lineno}, col {i+1}")
				# try numeric
				try:
					v = float(tok)
					values[i] = v
					continue
				except ValueError:
					pass
				low = tok.lower()
				if low == 'male' or low == 'm':
					values[i] = 1.0
				elif low == 'female' or low == 'f':
					values[i] = 0.0
				else:
					# possible header detection: if first non-checked line and skip allowed, skip it
					if skip_header_auto and not header_checked:
						skip_line = True
						break
					raise ValueError(f"Unrecognized token '{tok}' at line {lineno}, col {i+1}")
			header_checked = True
			if skip_line:
				continue
			rows.append(values)
	return rows


def print_sample(rows: List[List[float]], n=5) -> None:
	for r in rows[:n]:
		print(r)


def main():
	# default target file in the same folder
	default = Path(__file__).parent / 'Cleaned_gender.csv'
	import argparse

	parser = argparse.ArgumentParser(description='Read numeric/text dataset and convert to floats')
	parser.add_argument('file', nargs='?', default=str(default), help='path to input file')
	parser.add_argument('--delim', default=',', help='delimiter (default: ,)')
	parser.add_argument('--show', type=int, default=5, help='number of sample rows to print')
	args = parser.parse_args()

	try:
		data = read_numeric_file(args.file, delimiter=args.delim)
	except Exception as e:
		print(f"Error reading file: {e}", file=sys.stderr)
		sys.exit(1)

	print(f"Read {len(data)} rows, each with {len(data[0]) if data else 0} columns")
	print_sample(data, n=args.show)


if __name__ == '__main__':
	main()


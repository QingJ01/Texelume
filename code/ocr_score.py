"""Score text against the generated phrases with macOS Vision OCR."""

import argparse
import json
import subprocess
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path

from PIL import Image


def normalize(text):
    text = unicodedata.normalize('NFKC', text).upper()
    return ''.join(char for char in text if not char.isspace())


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        next_row = [i]
        for j, y in enumerate(b, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (x != y)))
        row = next_row
    return row[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('records', type=Path)
    parser.add_argument('evaluation', type=Path)
    args = parser.parse_args()
    records = {r['id']: r['expected'] for r in json.loads(args.records.read_text()) if r['domain'] == 'text'}
    methods = sorted(path for path in args.evaluation.iterdir() if path.is_dir())

    with tempfile.TemporaryDirectory(prefix='native-ocr-', dir=args.evaluation) as temporary:
        paths = []
        for method in methods:
            for stem in records:
                candidate = next(method.glob(f'{stem}.*'))
                with Image.open(candidate) as image:
                    enlarged = image.resize((image.width * 3, image.height * 3), Image.Resampling.BICUBIC)
                    path = Path(temporary) / f'{method.name}_{stem}.png'
                    enlarged.save(path)
                    paths.append(str(path))
        recognizer = Path(__file__).with_name('ocr.swift')
        output = subprocess.check_output(['swift', str(recognizer), *paths], text=True)

    summary = defaultdict(lambda: {'count': 0, 'edits': 0, 'characters': 0, 'exact_text_count': 0})
    for item in json.loads(output):
        method, stem = Path(item['path']).stem.split('_', 1)
        expected = normalize(''.join(records[stem]))
        actual = normalize(''.join(item['lines']))
        totals = summary[method]
        totals['count'] += 1
        totals['edits'] += edit_distance(expected, actual)
        totals['characters'] += len(expected)
        totals['exact_text_count'] += int(expected == actual)
        if len(records[stem]) > 1:
            totals['exact_id_count'] = totals.get('exact_id_count', 0) + int(normalize(records[stem][1]) in actual)
    for method, totals in summary.items():
        totals['character_error_rate'] = totals['edits'] / totals['characters']
        print(method, totals)
    (args.evaluation / 'ocr.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()

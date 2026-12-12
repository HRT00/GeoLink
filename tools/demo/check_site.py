"""Validate shipped evidence, media, and local URLs without a model runtime."""
from pathlib import Path
from urllib.parse import urlsplit, unquote
import csv
import json

from bs4 import BeautifulSoup
from PIL import Image
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / 'docs'
html = BeautifulSoup((SITE / 'index.html').read_text(encoding='utf-8'), 'html.parser')
raw = (SITE / 'data.js').read_text(encoding='utf-8')
data = json.loads(raw[raw.index('=')+1:].strip().removesuffix(';'))

for tag in html.find_all(True):
    for attribute in ['src', 'href', 'poster']:
        value = tag.get(attribute)
        if not value:
            continue
        url = urlsplit(value)
        if url.scheme or url.netloc:
            continue
        if url.path:
            target = (SITE / unquote(url.path)).resolve()
            assert target.is_relative_to(SITE.resolve()) and target.is_file(), value
        elif url.fragment:
            assert html.find(id=url.fragment), 'Missing fragment ' + value

for image in (SITE / 'assets').glob('*'):
    if image.suffix in {'.jpg', '.png', '.webp'}:
        with Image.open(image) as opened:
            opened.verify()
for case in data['cases']:
    assert len(case['panels']) == 6
    for filename in case['panels'].values():
        assert (SITE / filename).is_file()
for cloud in data['clouds']:
    points = json.loads((SITE / cloud['file']).read_text())
    assert len(points) == cloud['displayPoints'] <= cloud['totalPoints']
    assert all(len(p) == 6 and all(isinstance(c, int) and 0 <= c <= 255 for c in p[3:]) for p in points)

# Cross-check every published measurement against the archived paper HTML.
paper_path = ROOT / '.demo-work/paper.html'
if paper_path.exists():
    paper = BeautifulSoup(paper_path.read_text(encoding='utf-8'), 'html.parser')
    tables = paper.select('table.ltx_tabular')
    for key, offset in [('d2s',2), ('s2d',1), ('weather',1)]:
        protocol = data['protocols'][key]
        source_rows = tables[protocol['table']-1].select('tr')[2:]
        assert len(source_rows) == len(protocol['rows'])
        for source_row, saved in zip(source_rows, protocol['rows']):
            cells = [c.get_text(' ',strip=True) for c in source_row.select('th,td')]
            assert saved['name'] == cells[0]
            assert [v for pair in saved['values'] for v in pair] == list(map(float,cells[offset:]))
        assert paper.find(id=urlsplit(protocol['source']).fragment), protocol['source']

csv_rows = list(csv.DictReader((SITE/'assets/results.csv').open(encoding='utf-8')))
expected = sum(len(p['rows'])*len(p['domains']) for p in data['protocols'].values())
assert len(csv_rows) == expected == 106
assert all(0 <= float(row['recall_at_1_percent']) <= 100 and 0 <= float(row['average_precision_percent']) <= 100 for row in csv_rows)
reader = imageio_ffmpeg.read_frames(str(SITE/'assets/geolink-overview.mp4'))
metadata = next(reader)
assert abs(metadata['duration'] - 50) < 0.05, metadata
assert metadata['size'] == (1280,720), metadata
reader.close()
vtt = (SITE/'assets/overview.vtt').read_text(encoding='utf-8')
assert vtt.startswith('WEBVTT') and vtt.count('-->') == 5
assert '00:00:50.000' in vtt
print(f'PASS: local assets and anchors, images, 3 point clouds, {expected} published result rows, 50-second 1280x720 video, 5 caption chapters.')

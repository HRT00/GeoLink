"""Build the static demo's assets from pinned, public research sources."""
from pathlib import Path
import csv
import hashlib
import io
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from bs4 import BeautifulSoup
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / '.demo-work'
OUT = ROOT / 'docs/assets'
PAPER = 'https://arxiv.org/html/2604.13183v4'
REV = '076d58790e260f6d025433c4e6eaf52549c132dc'
HF = f'https://huggingface.co/datasets/ZhangHY/GeoLink-3D/resolve/{REV}/'


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        dest.write_bytes(response.content)
    return dest


def cloud(item):
    slug, label, path = item
    raw = download(HF + path, WORK / f'{slug}-points3D.txt')
    points = []
    for line in raw.read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        parts = line.split()
        points.append([*map(float, parts[1:4]), *map(int, parts[4:7])])
    arr = np.asarray(points)
    xyz = arr[:, :3]
    center = np.median(xyz, axis=0)
    radius = np.linalg.norm(xyz - center, axis=1)
    trimmed = arr[radius <= np.quantile(radius, 0.99)]
    rng = np.random.default_rng(2026)
    count = min(12000, len(trimmed))
    sample = trimmed[rng.choice(len(trimmed), count, replace=False)].copy()
    center = (sample[:, :3].min(axis=0) + sample[:, :3].max(axis=0)) / 2
    scale = np.linalg.norm(sample[:, :3] - center, axis=1).max()
    sample[:, :3] = (sample[:, :3] - center) / scale
    packed = [[round(float(v), 5) for v in p[:3]] + [int(v) for v in p[3:]] for p in sample]
    filename = f'cloud-{slug}.json'
    (OUT / filename).write_text(json.dumps(packed, separators=(',', ':')))
    return dict(id=slug, label=label, path=path, url=HF + path,
                file='assets/' + filename, totalPoints=len(arr), displayPoints=count,
                sha256=hashlib.sha256(raw.read_bytes()).hexdigest())


def main():
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    source = download('https://arxiv.org/src/2604.13183v4', WORK / 'paper-source.tar.gz')
    with tarfile.open(source) as archive:
        for member in archive.getmembers():
            target = (WORK / 'paper-source' / member.name).resolve()
            if not target.is_relative_to((WORK / 'paper-source').resolve()) or member.issym() or member.islnk():
                raise ValueError('Unsafe archive member')
        archive.extractall(WORK / 'paper-source')
    originals = WORK / 'paper-source/imgs'
    for name in ['overview', 'motivation_new', 'pca', 'TSNE', 'comp']:
        Image.open(originals / f'{name}.png').save(OUT / f'{name}.webp', lossless=True)
    # Exact panel crops from original Figure 5; no recoloring or generated pixels.
    pca = Image.open(originals / 'pca.png')
    assert pca.size == (1941, 959), 'Recheck panel coordinates if source changes'
    columns = [(133, 405), (430, 701), (744, 1013), (1041, 1313), (1357, 1628), (1656, 1928)]
    rows = [(77, 350), (373, 646), (667, 940)]
    kinds = ['drone', 'satellite', 'geolink-drone', 'geolink-satellite', 'baseline-drone', 'baseline-satellite']
    cases = []
    for i, (slug, label, detail) in enumerate([
        ('fog-rain', 'Fog + rain', 'Waterfront buildings and shoreline'),
        ('fog-snow', 'Fog + snow', 'Coastal park and curved shoreline'),
        ('rain-snow', 'Rain + snow', 'Building blocks and road layout'),
    ]):
        entry = dict(id=slug, label=label, detail=detail, panels={})
        for kind, (x0, x1) in zip(kinds, columns):
            filename = f'{slug}-{kind}.webp'
            pca.crop((x0, rows[i][0], x1, rows[i][1])).save(OUT / filename, lossless=True)
            entry['panels'][kind] = 'assets/' + filename
        cases.append(entry)
    html = download(PAPER, WORK / 'paper.html').read_text(encoding='utf-8')
    soup = BeautifulSoup(html, 'html.parser')
    tables = soup.select('table.ltx_tabular')
    domains = ['University-1652 → SUES-200', 'DenseUAV → SUES-200', 'SUES-200 → University-1652',
               'DenseUAV → University-1652', 'University-1652 → DenseUAV', 'SUES-200 → DenseUAV']
    protocols = {}
    for key, index, label, names, offset, source_id in [
        ('d2s', 1, 'Drone → Satellite', domains, 2, 'S4.T2'),
        ('s2d', 2, 'Satellite → Drone', domains[:4], 1, 'S4.T3'),
        ('weather', 3, 'Adverse weather', ['Fog + rain', 'Fog + snow', 'Rain + snow', 'Wind'], 1, 'S4.T4'),
    ]:
        records = []
        for row in tables[index].select('tr')[2:]:
            cells = [c.get_text(' ', strip=True) for c in row.select('th,td')]
            values = list(map(float, cells[offset:]))
            assert len(values) == len(names) * 2
            records.append(dict(name=cells[0], values=[values[k:k+2] for k in range(0, len(values), 2)]))
        protocols[key] = dict(label=label, domains=names, rows=records, source=PAPER + '#' + source_id,
                              table=index+1)
    configs = [
        ('university', 'University-1652 · 0839', 'Univerisity-1652-3D/0839_group0/points3D.txt'),
        ('sues', 'SUES-200 · 0001 · 150 m', 'SUES-200-3D/150/drone150_colmap_output/0001_group0/points3D.txt'),
        ('denseuav', 'DenseUAV · 000000', 'DenseUAV-3D/000000_group0/points3D.txt'),
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        clouds = list(pool.map(cloud, configs))
    data = dict(source=PAPER, protocols=protocols, cases=cases, clouds=clouds)
    (ROOT / 'docs/data.js').write_text('window.GEOLINK_DATA = ' + json.dumps(data, ensure_ascii=False, indent=2) + ';\n', encoding='utf-8')
    with (OUT / 'results.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['protocol', 'transfer_or_weather', 'method', 'recall_at_1_percent', 'average_precision_percent', 'source'])
        for protocol in protocols.values():
            for row in protocol['rows']:
                for domain, pair in zip(protocol['domains'], row['values']):
                    writer.writerow([protocol['label'], domain, row['name'], *pair, protocol['source']])
    (OUT / 'provenance.json').write_text(json.dumps(dict(paper=PAPER, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        pointcloud_revision=REV, clouds=clouds, pca_crop_columns=columns, pca_crop_rows=rows,
        cloud_processing='Remove farthest 1% from median center; deterministic random sample (seed 2026), center and uniform scale for display. RGB preserved. These samples are not model inputs or retrieval predictions.'), indent=2), encoding='utf-8')
    print(json.dumps({'cases': len(cases), 'protocols': len(protocols), 'clouds': clouds}, indent=2))


if __name__ == '__main__':
    main()

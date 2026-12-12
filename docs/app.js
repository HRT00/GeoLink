/* GeoLink's static demos: published evidence and actual released point clouds. */
'use strict';
(() => {
  const data = window.GEOLINK_DATA;
  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => [...document.querySelectorAll(selector)];
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  // Native playback remains under the visitor's control.
  const video = $('#overview-film');
  $$('[data-seek]').forEach(button => button.addEventListener('click', () => {
    video.currentTime = Number(button.dataset.seek);
    video.play().catch(() => { /* Browser may require the native play control. */ });
  }));
  video.addEventListener('timeupdate', () => {
    const chapter = Math.min(4, Math.floor(video.currentTime / 10));
    $$('[data-seek]').forEach((button, index) => {
      button.classList.toggle('active', index === chapter);
      if (index === chapter) button.setAttribute('aria-current', 'true');
      else button.removeAttribute('aria-current');
    });
  });

  const dialog = $('#figure-dialog');
  $$('[data-lightbox]').forEach(link => link.addEventListener('click', event => {
    event.preventDefault();
    $('#dialog-image').src = link.href;
    $('#dialog-image').alt = link.querySelector('img')?.alt || 'Original paper figure';
    dialog.showModal();
  }));
  $('#close-figure').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
  $('#copy-citation').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText($('#bibtex').textContent);
      $('#copy-status').textContent = 'Citation copied.';
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents($('#bibtex'));
      selection.removeAllRanges();
      selection.addRange(range);
      $('#copy-status').textContent = 'Citation selected. Press Ctrl+C (or Cmd+C) to copy.';
    }
  });

  // Original Figure 5 panels; only the reveal boundary is interactive.
  function setCase(index) {
    const entry = data.cases[index];
    $$('[data-case]').forEach(button => button.setAttribute('aria-pressed', String(Number(button.dataset.case) === index)));
    $('#case-description').textContent = entry.label + ' · ' + entry.detail;
    for (const view of ['drone', 'satellite']) {
      for (const [suffix, kind, label] of [['input', view, 'Input'], ['baseline', 'baseline-' + view, 'CV-Cities PCA'], ['ours', 'geolink-' + view, 'GeoLink PCA']]) {
        const img = $('#' + view + '-' + suffix);
        img.src = entry.panels[kind];
        img.alt = label + ' · ' + view + ' view · ' + entry.label;
      }
    }
  }
  $$('[data-case]').forEach(button => button.addEventListener('click', () => setCase(Number(button.dataset.case))));
  const compare = $('#compare-range');
  function setReveal(value) {
    const bounded = Math.max(0, Math.min(100, value));
    compare.value = bounded;
    compare.setAttribute('aria-valuetext', `${Math.round(bounded)}% GeoLink, ${100 - Math.round(bounded)}% CV-Cities`);
    $$('.comparison').forEach(panel => {
      panel.style.setProperty('--split', bounded + '%');
      panel.querySelector('.ours').hidden = bounded < 20;
      panel.querySelector('.prior').hidden = bounded > 80;
    });
  }
  compare.addEventListener('input', () => setReveal(Number(compare.value)));
  $$('.comparison').forEach(panel => {
    let dragging = false;
    const move = event => {
      const bounds = panel.getBoundingClientRect();
      setReveal(100 * (event.clientX - bounds.left) / bounds.width);
    };
    panel.addEventListener('pointerdown', event => { dragging = true; panel.setPointerCapture(event.pointerId); move(event); });
    panel.addEventListener('pointermove', event => { if (dragging) move(event); });
    panel.addEventListener('pointerup', () => { dragging = false; });
    panel.addEventListener('pointercancel', () => { dragging = false; });
  });
  setCase(0);
  setReveal(50);

  // Keep the displayed chart, table, delta, source, and protocol in sync.
  let protocolKey = 'd2s', domainIndex = 0, metricIndex = 0, sortIndex = 0, descending = true;
  function setProtocol() {
    protocolKey = $('#protocol-select').value;
    const protocol = data.protocols[protocolKey];
    domainIndex = 0;
    $('#domain-select').replaceChildren(...protocol.domains.map((name, index) => new Option(name, String(index))));
    $('label[for="domain-select"]').textContent = protocolKey === 'weather' ? 'Weather condition' : 'Train → evaluate';
    renderResults();
  }
  function renderResults() {
    const protocol = data.protocols[protocolKey];
    const rows = protocol.rows.map(row => ({name: row.name, values: row.values[domainIndex]}));
    const ours = rows.find(row => row.name === 'GeoLink');
    const best = [0, 1].map(index => Math.max(...rows.map(row => row.values[index])));
    const bestPrior = Math.max(...rows.filter(row => row.name !== 'GeoLink').map(row => row.values[metricIndex]));
    const delta = ours.values[metricIndex] - bestPrior;
    const metric = metricIndex === 0 ? 'Recall@1' : 'Average precision';
    $('#headline-number').textContent = ours.values[metricIndex].toFixed(2) + '%';
    $('#headline-label').textContent = 'GeoLink ' + metric + ' · ' + protocol.domains[domainIndex];
    $('#headline-delta').textContent = `${delta >= 0 ? '+' : '−'}${Math.abs(delta).toFixed(2)} pp vs. the strongest reported baseline in this setting`;
    $('#table-caption').textContent = protocol.label + ' · Table ' + protocol.table;
    $('#table-source').href = protocol.source;
    $('#table-source').textContent = 'Table ' + protocol.table + ' of arXiv v4';
    $('#result-note').textContent = protocolKey === 'weather'
      ? 'Weather protocol: train on University-1652, evaluate on SUES-200, Drone → Satellite. Scores are the paper’s reported weather results.'
      : 'Transfer labels denote training dataset → evaluation dataset. SUES-200 results are averaged over 150 m, 200 m, 250 m, and 300 m. U1652 = University-1652; DUAV = DenseUAV.';
    const sorted = [...rows].sort((a, b) => (descending ? -1 : 1) * (a.values[sortIndex] - b.values[sortIndex]));
    $('#results-body').replaceChildren(...sorted.map(row => {
      const tr = document.createElement('tr');
      if (row.name === 'GeoLink') tr.className = 'ours';
      [row.name, ...row.values.map(value => value.toFixed(2))].forEach((value, index) => {
        const td = document.createElement('td');
        td.textContent = value;
        if (index && row.values[index - 1] === best[index - 1]) td.className = 'best';
        tr.append(td);
      });
      return tr;
    }));
    $$('[data-sort]').forEach(button => button.parentElement.setAttribute('aria-sort', Number(button.dataset.sort) === sortIndex ? (descending ? 'descending' : 'ascending') : 'none'));
    $$('[data-metric]').forEach(button => button.setAttribute('aria-pressed', String(Number(button.dataset.metric) === metricIndex)));
    const chartRows = [...rows].sort((a, b) => b.values[metricIndex] - a.values[metricIndex]);
    $('#result-chart').replaceChildren(...chartRows.map(row => {
      const item = document.createElement('div');
      item.className = 'bar-row' + (row.name === 'GeoLink' ? ' ours' : '');
      const name = document.createElement('span'); name.className = 'bar-name'; name.textContent = row.name;
      const track = document.createElement('div'); track.className = 'bar-track';
      const fill = document.createElement('div'); fill.className = 'bar-fill'; fill.style.width = row.values[metricIndex] + '%'; track.append(fill);
      const value = document.createElement('span'); value.className = 'bar-number'; value.textContent = row.values[metricIndex].toFixed(2);
      item.append(name, track, value);
      return item;
    }));
    $('#result-chart').setAttribute('aria-label', `${metric}, ${protocol.domains[domainIndex]}. ${chartRows.map(row => row.name + ' ' + row.values[metricIndex] + '%').join('; ')}`);
  }
  $('#protocol-select').addEventListener('change', setProtocol);
  $('#domain-select').addEventListener('change', event => { domainIndex = Number(event.target.value); renderResults(); });
  $$('[data-metric]').forEach(button => button.addEventListener('click', () => { metricIndex = Number(button.dataset.metric); sortIndex = metricIndex; descending = true; renderResults(); }));
  $$('[data-sort]').forEach(button => button.addEventListener('click', () => { const next = Number(button.dataset.sort); descending = next === sortIndex ? !descending : true; sortIndex = next; renderResults(); }));
  setProtocol();

  // Lightweight orthographic viewer. No external scripts or inference service.
  const canvas = $('#point-cloud');
  const context = canvas.getContext('2d');
  let points = [], yaw = -0.5, pitch = 0.65, zoom = 1, rotating = !reducedMotion.matches;
  let dragging = false, lastX = 0, lastY = 0, requestId = 0, visible = false, lastTime = 0, loadId = 0;
  const cache = new Map();
  let width = 0, height = 0;
  function sizeCanvas() {
    const rect = canvas.getBoundingClientRect();
    width = rect.width; height = rect.height;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
    if (context) context.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw();
  }
  function draw() {
    if (!context || !width) return;
    context.fillStyle = '#0c1927'; context.fillRect(0, 0, width, height);
    context.strokeStyle = '#183244'; context.lineWidth = 0.6;
    for (let x = 0; x < width; x += 42) { context.beginPath(); context.moveTo(x, 0); context.lineTo(x, height); context.stroke(); }
    for (let y = 0; y < height; y += 42) { context.beginPath(); context.moveTo(0, y); context.lineTo(width, y); context.stroke(); }
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const scale = Math.min(width, height) * 0.43 * zoom;
    const rendered = points.map(p => {
      const x = p[0] * cy + p[2] * sy, z = -p[0] * sy + p[2] * cy;
      return {x: x * scale + width / 2, y: (p[1] * cp - z * sp) * scale + height / 2, z: p[1] * sp + z * cp, color:p[6]};
    });
    rendered.sort((a, b) => a.z - b.z);
    const dot = Math.max(1.5, Math.min(2.4, width / 340)) * Math.sqrt(zoom);
    for (const p of rendered) { context.fillStyle = p.color; context.fillRect(p.x, p.y, dot, dot); }
  }
  function animate(time) {
    requestId = 0;
    if (!visible || document.hidden || !rotating || dragging || !points.length) return;
    if (time - lastTime >= 35) {
      yaw += Math.min(time - (lastTime || time), 60) * 0.00012;
      lastTime = time;
      draw();
    }
    requestId = requestAnimationFrame(animate);
  }
  function schedule() {
    if (!requestId && visible && !document.hidden && rotating && !dragging && points.length) {
      lastTime = 0; requestId = requestAnimationFrame(animate);
    }
  }
  function rotationButton() {
    $('#rotate-toggle').setAttribute('aria-pressed', String(rotating));
    $('#rotate-toggle').textContent = rotating ? 'Pause rotation' : 'Resume rotation';
  }
  async function loadScene(index) {
    const serial = ++loadId, scene = data.clouds[index];
    points = []; draw();
    $('#cloud-status').textContent = 'Loading point cloud…';
    $('#cloud-name').textContent = scene.label;
    $('#cloud-source').href = scene.url;
    $('#cloud-meta').textContent = `${scene.displayPoints.toLocaleString()} displayed points from ${scene.totalPoints.toLocaleString()} released points. Source: ${scene.path}`;
    try {
      if (!context) throw new Error('Canvas not supported');
      if (!cache.has(index)) {
        const response = await fetch(scene.file);
        if (!response.ok) throw new Error('Point-cloud download failed');
        const raw = await response.json();
        if (!Array.isArray(raw) || !raw.length) throw new Error('Empty point cloud');
        cache.set(index, raw.map(p => [...p, `rgb(${p[3]},${p[4]},${p[5]})`]));
      }
      if (serial !== loadId) return;
      points = cache.get(index);
      $('#cloud-status').textContent = '';
      resetCamera(); draw(); schedule();
    } catch {
      if (serial === loadId) $('#cloud-status').textContent = 'Unable to load this scene. Try another scene or download the original point cloud.';
    }
  }
  function setZoom(value) {
    zoom = Math.max(0.6, Math.min(2.4, Math.round(value * 10) / 10));
    $('#cloud-zoom').value = zoom;
    $('#zoom-value').textContent = zoom.toFixed(1) + '×';
    draw();
  }
  function resetCamera() { yaw = -0.5; pitch = 0.65; setZoom(1); }
  $('#scene-select').addEventListener('change', event => loadScene(Number(event.target.value)));
  $('#rotate-toggle').addEventListener('click', () => { rotating = !rotating; rotationButton(); schedule(); });
  $('#reset-camera').addEventListener('click', resetCamera);
  $('#cloud-zoom').addEventListener('input', event => setZoom(Number(event.target.value)));
  canvas.addEventListener('pointerdown', event => { dragging = true; lastX = event.clientX; lastY = event.clientY; canvas.setPointerCapture(event.pointerId); });
  canvas.addEventListener('pointermove', event => {
    if (!dragging) return;
    yaw += (event.clientX - lastX) * 0.008; pitch = Math.max(-1.5, Math.min(1.5, pitch + (event.clientY - lastY) * 0.008));
    lastX = event.clientX; lastY = event.clientY; draw();
  });
  for (const event of ['pointerup', 'pointercancel']) canvas.addEventListener(event, () => { dragging = false; schedule(); });
  canvas.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '+', '=', '-'].includes(event.key)) return;
    event.preventDefault();
    if (event.key === 'ArrowLeft') yaw -= 0.12;
    if (event.key === 'ArrowRight') yaw += 0.12;
    if (event.key === 'ArrowUp') pitch -= 0.12;
    if (event.key === 'ArrowDown') pitch += 0.12;
    if (event.key === '+' || event.key === '=') setZoom(zoom + 0.1);
    if (event.key === '-') setZoom(zoom - 0.1);
    pitch = Math.max(-1.5, Math.min(1.5, pitch)); draw();
  });
  reducedMotion.addEventListener('change', event => { if (event.matches) { rotating = false; rotationButton(); } });
  document.addEventListener('visibilitychange', schedule);
  new ResizeObserver(sizeCanvas).observe(canvas);
  new IntersectionObserver(entries => {
    visible = entries[0].isIntersecting;
    if (visible) schedule();
  }, {rootMargin:'100px'}).observe(canvas);
  rotationButton(); sizeCanvas(); loadScene(0);
})();

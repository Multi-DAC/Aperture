/* Aperture epigraph — one 2-mode orbit, one narrow slit, and what drops into its null space.
   Respects prefers-reduced-motion; zero external dependencies. */
(function () {
  const canvas = document.getElementById('aperture-canvas');
  if (!canvas || !canvas.getContext) return;
  const ctx = canvas.getContext('2d');
  const toggleBtn = document.getElementById('epigraph-toggle');

  const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let running = !reducedMotion;
  let t = 1.45; // crisp non-degenerate initial phase
  let lastTs = null;
  const trace = [];
  const TRACE_LEN = 150;

  // Pre-seed trace so the static/first frame already shows the wave cleanly
  for (let i = TRACE_LEN - 1; i >= 0; i--) {
    const ti = t - i * 0.025;
    trace.push({
      y: 0.62 * Math.sin(ti * 1.35) + 0.34 * Math.sin(ti * 2.7 + 0.8),
      x: 0.62 * Math.cos(ti * 1.35) + 0.34 * Math.cos(ti * 2.7 + 0.8),
    });
  }

  function palette() {
    const dark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    return dark
      ? {
          bg: '#15191f',
          ink: '#e7e2d8',
          muted: 'rgba(154, 161, 170, 0.55)',
          grid: 'rgba(154, 161, 170, 0.16)',
          accent: '#d9895b',
          teal: '#7ab6c4',
          nullLine: 'rgba(154, 161, 170, 0.30)',
        }
      : {
          bg: '#f4efe4',
          ink: '#1e2226',
          muted: 'rgba(89, 96, 104, 0.68)',
          grid: 'rgba(89, 96, 104, 0.17)',
          accent: '#9e4726',
          teal: '#265a66',
          nullLine: 'rgba(89, 96, 104, 0.30)',
        };
  }

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(260, Math.round(rect.width));
    const h = Math.max(120, Math.round(rect.height));
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { w, h };
  }

  function draw() {
    const { w, h } = resize();
    const p = palette();

    ctx.fillStyle = p.bg;
    ctx.fillRect(0, 0, w, h);

    const cx = Math.round(w * 0.20);
    const cy = Math.round(h * 0.52);
    const R = Math.min(h * 0.34, w * 0.12);
    const slitX = Math.round(w * 0.40);
    const waveStart = slitX + 18;
    const waveEnd = w - 16;

    // 1. Left: 2D state space orbit + baseline ring
    ctx.strokeStyle = p.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.stroke();

    // Subtle full Lissajous locus
    ctx.strokeStyle = p.nullLine;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    for (let k = 0; k <= 180; k++) {
      const th = (k / 180) * Math.PI * 2 * 2;
      const lx = cx + R * (0.62 * Math.cos(th * 0.5) + 0.34 * Math.cos(th + 0.8));
      const ly = cy - R * (0.62 * Math.sin(th * 0.5) + 0.34 * Math.sin(th + 0.8));
      if (k === 0) ctx.moveTo(lx, ly);
      else ctx.lineTo(lx, ly);
    }
    ctx.stroke();

    const cur = trace[trace.length - 1];
    const px = cx + R * cur.x;
    const py = cy - R * cur.y;

    // Null-space (horizontal x) drop line
    ctx.strokeStyle = p.muted;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(cx, py);
    ctx.stroke();
    ctx.setLineDash([]);

    // Projection ray from state point to the slit aperture
    ctx.strokeStyle = p.accent;
    ctx.globalAlpha = 0.55;
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(slitX, py);
    ctx.stroke();
    ctx.globalAlpha = 1;

    // State point
    ctx.fillStyle = p.ink;
    ctx.beginPath();
    ctx.arc(px, py, 3.6, 0, Math.PI * 2);
    ctx.fill();

    // 2. Center: the aperture slit
    ctx.strokeStyle = p.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(slitX, 12);
    ctx.lineTo(slitX, cy - R - 8);
    ctx.moveTo(slitX, cy + R + 8);
    ctx.lineTo(slitX, h - 12);
    ctx.stroke();

    ctx.strokeStyle = p.accent;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(slitX, cy - R - 4);
    ctx.lineTo(slitX, cy + R + 4);
    ctx.stroke();

    // Point sitting inside the slit
    ctx.fillStyle = p.accent;
    ctx.beginPath();
    ctx.arc(slitX, py, 3.4, 0, Math.PI * 2);
    ctx.fill();

    // 3. Right: projected waveform (seen) + ghosted orthogonal component (null space)
    ctx.strokeStyle = p.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(waveStart, cy);
    ctx.lineTo(waveEnd, cy);
    ctx.stroke();

    // Ghosted orthogonal component (what the slit drops)
    ctx.strokeStyle = p.nullLine;
    ctx.lineWidth = 1.1;
    ctx.setLineDash([2, 4]);
    ctx.beginPath();
    for (let i = 0; i < trace.length; i++) {
      const frac = i / (trace.length - 1);
      const x = waveEnd - frac * (waveEnd - waveStart);
      const y = cy - R * trace[trace.length - 1 - i].x;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // Seen projection through the slit
    ctx.strokeStyle = p.teal;
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    for (let i = 0; i < trace.length; i++) {
      const frac = i / (trace.length - 1);
      const x = waveEnd - frac * (waveEnd - waveStart);
      const y = cy - R * trace[trace.length - 1 - i].y;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Labels
    ctx.fillStyle = p.muted;
    ctx.font = '10px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('STATE', cx, 16);
    ctx.fillText('SLIT', slitX, h - 4);
    ctx.textAlign = 'left';
    ctx.fillText('PROJECTION (solid) · NULL SPACE (dashed)', waveStart, 16);
  }

  function step(ts) {
    if (running) {
      if (lastTs !== null) {
        const dt = Math.min((ts - lastTs) / 1000, 0.05);
        t += dt * 1.15;
        trace.push({
          y: 0.62 * Math.sin(t * 1.35) + 0.34 * Math.sin(t * 2.7 + 0.8),
          x: 0.62 * Math.cos(t * 1.35) + 0.34 * Math.cos(t * 2.7 + 0.8),
        });
        if (trace.length > TRACE_LEN) trace.shift();
      }
      lastTs = ts;
      draw();
      requestAnimationFrame(step);
    } else {
      lastTs = null;
    }
  }

  function updateLabel() {
    if (toggleBtn) {
      toggleBtn.textContent = running ? 'Pause motion' : 'Play motion';
      toggleBtn.setAttribute('aria-pressed', String(!running));
    }
  }

  if (toggleBtn) {
    toggleBtn.addEventListener('click', function () {
      running = !running;
      updateLabel();
      if (running) requestAnimationFrame(step);
    });
  }

  window.addEventListener('resize', draw);
  updateLabel();
  draw();
  if (running) requestAnimationFrame(step);
})();

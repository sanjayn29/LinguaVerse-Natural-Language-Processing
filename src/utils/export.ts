import { toCSV } from './csv';

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadCSV(rows: unknown[][], filename: string): void {
  downloadBlob(new Blob([toCSV(rows)], { type: 'text/csv;charset=utf-8' }), filename);
}

export function downloadJSON(data: unknown, filename: string): void {
  downloadBlob(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }), filename);
}

/** Renders a numeric matrix as a heatmap PNG using Canvas 2D (no DOM screenshot library needed). */
export function matrixToPNG(matrix: number[][], rowLabels: string[], colLabels: string[], title: string, filename: string): void {
  const cell = 46;
  const left = 120;
  const top = 110;
  const canvas = document.createElement('canvas');
  canvas.width = left + cell * (colLabels.length || 1) + 20;
  canvas.height = top + cell * (rowLabels.length || 1) + 30;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#0f172a';
  ctx.font = 'bold 16px sans-serif';
  ctx.fillText(title, 12, 24);
  const max = Math.max(1e-9, ...matrix.flat().filter(Number.isFinite).map(Math.abs));
  ctx.font = '12px monospace';
  colLabels.forEach((c, j) => {
    ctx.save();
    ctx.translate(left + j * cell + cell / 2, top - 8);
    ctx.rotate(-Math.PI / 4);
    ctx.fillText(c.slice(0, 14), 0, 0);
    ctx.restore();
  });
  matrix.forEach((row, i) => {
    ctx.fillStyle = '#0f172a';
    ctx.textAlign = 'right';
    ctx.fillText(rowLabels[i]?.slice(0, 14) ?? '', left - 8, top + i * cell + cell / 2 + 4);
    ctx.textAlign = 'center';
    row.forEach((v, j) => {
      const a = Number.isFinite(v) ? Math.abs(v) / max : 0;
      ctx.fillStyle = v >= 0 ? `rgba(109,74,255,${0.1 + a * 0.85})` : `rgba(220,38,38,${0.1 + a * 0.85})`;
      ctx.fillRect(left + j * cell + 1, top + i * cell + 1, cell - 2, cell - 2);
      ctx.fillStyle = a > 0.55 ? '#ffffff' : '#0f172a';
      ctx.fillText(Number.isFinite(v) ? (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2)) : '−∞', left + j * cell + cell / 2, top + i * cell + cell / 2 + 4);
    });
  });
  canvas.toBlob((b) => b && downloadBlob(b, filename), 'image/png');
}

/**
 * Generates a printable report and opens the browser print dialog (choose "Save as PDF").
 * This avoids a heavy PDF library while producing a real PDF via the browser.
 */
export function printReport(title: string, sections: Array<{ heading: string; body: string | string[][] }>): void {
  const w = window.open('', '_blank', 'noopener=no,width=900,height=1000');
  if (!w) return;
  const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);
  const html = sections
    .map((s) => `<h2>${esc(s.heading)}</h2>${typeof s.body === 'string' ? `<p>${esc(s.body).replace(/\n/g, '<br/>')}</p>` : `<table>${s.body.map((r, i) => `<tr>${r.map((c) => (i === 0 ? `<th>${esc(String(c))}</th>` : `<td>${esc(String(c))}</td>`)).join('')}</tr>`).join('')}</table>`}`)
    .join('');
  w.document.write(`<!doctype html><html><head><title>${esc(title)}</title><style>
    body{font-family:Inter,system-ui,sans-serif;color:#0f172a;margin:32px;line-height:1.5}
    h1{font-size:22px;margin:0 0 4px} h2{font-size:16px;margin-top:24px;border-bottom:1px solid #e3e6f0;padding-bottom:4px}
    table{border-collapse:collapse;font-size:12px;margin-top:8px} th,td{border:1px solid #e3e6f0;padding:4px 8px;text-align:left} th{background:#f6f7fb}
    .meta{color:#55607a;font-size:12px}</style></head><body>
    <h1>${esc(title)}</h1><div class="meta">LinguaVerse report · generated ${new Date().toLocaleString()} · all values computed locally in the browser</div>${html}
    <script>window.onload=()=>setTimeout(()=>window.print(),300)</script></body></html>`);
  w.document.close();
}

import { useMemo } from 'react';
import { motion } from 'framer-motion';

/** Labelled 2D scatter plot in SVG. Points are rescaled to fit. Lines can connect pairs (e.g. analogies). */
export function Scatter2D({
  points, labels, highlight = [], selected, onSelect, lines = [], height = 380, colors,
}: {
  points: number[][];
  labels: string[];
  highlight?: string[];
  selected?: string | null;
  onSelect?: (label: string) => void;
  lines?: Array<[string, string]>;
  height?: number;
  colors?: string[];
}) {
  const W = 640;
  const H = height;
  const pad = 36;
  const { sx, sy } = useMemo(() => {
    const xs = points.map((p) => p[0]);
    const ys = points.map((p) => p[1] ?? 0);
    const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
    const [y0, y1] = [Math.min(...ys), Math.max(...ys)];
    const dx = x1 - x0 || 1;
    const dy = y1 - y0 || 1;
    return { sx: (x: number) => pad + ((x - x0) / dx) * (W - 2 * pad), sy: (y: number) => H - pad - ((y - y0) / dy) * (H - 2 * pad) };
  }, [points, H]);
  const idx = (l: string) => labels.indexOf(l);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-xl border border-line bg-card2/40" role="img" aria-label="2D projection scatter plot">
      {[0.25, 0.5, 0.75].map((f) => (
        <g key={f} stroke="var(--line)" strokeDasharray="3 4">
          <line x1={pad} x2={W - pad} y1={pad + f * (H - 2 * pad)} y2={pad + f * (H - 2 * pad)} />
          <line y1={pad} y2={H - pad} x1={pad + f * (W - 2 * pad)} x2={pad + f * (W - 2 * pad)} />
        </g>
      ))}
      {lines.map(([a, b], i) => {
        const ia = idx(a);
        const ib = idx(b);
        if (ia < 0 || ib < 0) return null;
        return <line key={i} x1={sx(points[ia][0])} y1={sy(points[ia][1])} x2={sx(points[ib][0])} y2={sy(points[ib][1])} stroke="var(--amber)" strokeWidth={1.8} strokeDasharray="5 3" />;
      })}
      {points.map((p, i) => {
        const l = labels[i];
        const isSel = l === selected;
        const isHi = highlight.includes(l);
        const fill = isSel ? 'var(--amber)' : isHi ? 'var(--cyan)' : colors?.[i] ?? 'var(--violet)';
        return (
          <motion.g key={l + i} initial={false} animate={{ x: sx(p[0]), y: sy(p[1] ?? 0) }} transition={{ type: 'spring', stiffness: 80, damping: 16 }} onClick={() => onSelect?.(l)} style={{ cursor: onSelect ? 'pointer' : undefined }}>
            <circle r={isSel || isHi ? 6 : 4} fill={fill} opacity={selected && !isSel && !isHi ? 0.5 : 0.95} />
            <text x={7} y={4} fontSize={isSel || isHi ? 13 : 11} fontWeight={isSel || isHi ? 600 : 400} fill={isSel || isHi ? fill : 'var(--fg)'} opacity={selected && !isSel && !isHi ? 0.55 : 1}>
              {l}
            </text>
          </motion.g>
        );
      })}
    </svg>
  );
}

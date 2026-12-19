import { useMemo, useState, type ReactNode } from 'react';
import katex from 'katex';
import { motion } from 'framer-motion';
import { Check, Copy } from 'lucide-react';
import { cx } from './ui';
import { fmt } from '../../utils/math';

export function Tex({ tex, block = false, className }: { tex: string; block?: boolean; className?: string }) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(tex, { displayMode: block, throwOnError: false, strict: false });
    } catch {
      return tex;
    }
  }, [tex, block]);
  return <span className={cx(block && 'block overflow-x-auto py-1', className)} dangerouslySetInnerHTML={{ __html: html }} />;
}

/** Interpolates violet (positive) / coral (negative) intensity for a value in [-1, 1] relative to max abs. */
export function heatColor(v: number, maxAbs: number, positiveOnly = false): string {
  if (!Number.isFinite(v)) return 'transparent';
  const a = maxAbs > 0 ? Math.min(1, Math.abs(v) / maxAbs) : 0;
  if (positiveOnly || v >= 0) return `color-mix(in srgb, var(--violet) ${Math.round(a * 85)}%, transparent)`;
  return `color-mix(in srgb, var(--coral) ${Math.round(a * 85)}%, transparent)`;
}

export function MatrixView({
  data, rowLabels, colLabels, digits = 2, heat = true, highlightRow, highlightCol, title, maxCols = 40, editable, onEdit, positiveOnly, cellSize = 'md', onCellClick, selected,
}: {
  data: number[][];
  rowLabels?: string[];
  colLabels?: string[];
  digits?: number;
  heat?: boolean;
  highlightRow?: number;
  highlightCol?: number;
  title?: ReactNode;
  maxCols?: number;
  editable?: boolean;
  onEdit?: (r: number, c: number, v: number) => void;
  positiveOnly?: boolean;
  cellSize?: 'sm' | 'md';
  onCellClick?: (r: number, c: number) => void;
  selected?: [number, number] | null;
}) {
  const maxAbs = useMemo(() => Math.max(1e-9, ...data.flat().filter(Number.isFinite).map(Math.abs)), [data]);
  if (!data.length) return null;
  const cols = Math.min(data[0].length, maxCols);
  const pad = cellSize === 'sm' ? 'px-1 py-0.5 text-[10px]' : 'px-1.5 py-1 text-xs';
  return (
    <div className="max-w-full overflow-auto scrollbar-thin">
      {title && <div className="mb-1 text-xs font-semibold text-muted">{title}</div>}
      <table className="border-separate border-spacing-0.5 font-mono">
        {colLabels && (
          <thead>
            <tr>
              {rowLabels && <th />}
              {colLabels.slice(0, cols).map((c, j) => (
                <th key={j} className={cx('max-w-[6rem] truncate px-1 text-[10px] font-medium text-muted', highlightCol === j && 'text-violet')} title={c}>
                  {c}
                </th>
              ))}
              {data[0].length > cols && <th className="text-[10px] text-muted">+{data[0].length - cols}</th>}
            </tr>
          </thead>
        )}
        <tbody>
          {data.map((row, i) => (
            <tr key={i}>
              {rowLabels && <th className={cx('max-w-[8rem] truncate pr-1 text-right text-[10px] font-medium text-muted', highlightRow === i && 'text-violet')} title={rowLabels[i]}>{rowLabels[i]}</th>}
              {row.slice(0, cols).map((v, j) => {
                const isSel = selected && selected[0] === i && selected[1] === j;
                return (
                  <td
                    key={j}
                    onClick={onCellClick ? () => onCellClick(i, j) : undefined}
                    className={cx('rounded text-center tabular-nums transition-colors', pad, (highlightRow === i || highlightCol === j) && 'ring-1 ring-violet/60', isSel && 'ring-2 ring-cyan', onCellClick && 'cursor-pointer hover:ring-1 hover:ring-cyan')}
                    style={{ background: heat ? heatColor(v, maxAbs, positiveOnly) : undefined }}
                  >
                    {editable ? (
                      <input
                        aria-label={`cell ${i + 1},${j + 1}`}
                        className="w-12 bg-transparent text-center outline-none"
                        defaultValue={v}
                        type="number"
                        step={0.1}
                        onBlur={(e) => {
                          const n = Number(e.target.value);
                          if (Number.isFinite(n)) onEdit?.(i, j, n);
                          else e.target.value = String(v);
                        }}
                      />
                    ) : v === -Infinity ? (
                      '−∞'
                    ) : (
                      fmt(v, digits)
                    )}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function TokenChip({ children, tone = 'neutral', title, onClick, active, strike, index }: { children: ReactNode; tone?: 'neutral' | 'violet' | 'cyan' | 'emerald' | 'amber' | 'coral'; title?: string; onClick?: () => void; active?: boolean; strike?: boolean; index?: number }) {
  const t = {
    neutral: 'border-line bg-card2 text-fg',
    violet: 'border-violet/40 bg-violet/10 text-fg',
    cyan: 'border-cyan/40 bg-cyan/10 text-fg',
    emerald: 'border-emerald/40 bg-emerald/10 text-fg',
    amber: 'border-amber/40 bg-amber/10 text-fg',
    coral: 'border-coral/40 bg-coral/10 text-coral',
  }[tone];
  const El = onClick ? 'button' : 'span';
  return (
    <motion.span layout initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25, delay: (index ?? 0) * 0.02 }} className="inline-flex">
      <El
        type={onClick ? 'button' : undefined}
        onClick={onClick}
        title={title}
        className={cx('inline-flex items-center rounded-md border px-1.5 py-0.5 font-mono text-xs whitespace-pre', t, active && 'ring-2 ring-violet', strike && 'line-through opacity-70', onClick && 'cursor-pointer hover:ring-1 hover:ring-violet')}
      >
        {children}
      </El>
    </motion.span>
  );
}

export function Bar({ value, max = 1, tone = 'violet', label, right }: { value: number; max?: number; tone?: 'violet' | 'cyan' | 'emerald' | 'amber' | 'coral'; label?: ReactNode; right?: ReactNode }) {
  const pct = max > 0 ? Math.max(0, Math.min(100, (value / max) * 100)) : 0;
  const c = { violet: 'bg-violet', cyan: 'bg-cyan', emerald: 'bg-emerald', amber: 'bg-amber', coral: 'bg-coral' }[tone];
  return (
    <div className="flex items-center gap-2 text-xs">
      {label !== undefined && <div className="w-24 shrink-0 truncate font-mono" title={typeof label === 'string' ? label : undefined}>{label}</div>}
      <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-card2 ring-1 ring-line">
        <motion.div className={cx('h-full rounded-full', c)} initial={false} animate={{ width: `${pct}%` }} transition={{ duration: 0.4 }} />
      </div>
      {right !== undefined && <div className="w-16 shrink-0 text-right font-mono tabular-nums text-muted">{right}</div>}
    </div>
  );
}

export function CopyButton({ text, label = 'Copy' }: { text: string; label?: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      type="button"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setDone(true);
          setTimeout(() => setDone(false), 1500);
        } catch {
          /* clipboard unavailable */
        }
      }}
      className="inline-flex items-center gap-1 rounded-md border border-line bg-card2 px-2 py-1 text-xs text-muted hover:text-fg"
    >
      {done ? <Check className="h-3.5 w-3.5 text-emerald" /> : <Copy className="h-3.5 w-3.5" />}
      {done ? 'Copied' : label}
    </button>
  );
}

const PY_KEYWORDS = /\b(import|from|as|def|return|for|in|if|elif|else|while|class|with|lambda|None|True|False|and|or|not|print|range|len|yield|try|except|raise|pass|is)\b/g;

function highlightPython(line: string): ReactNode[] {
  const out: ReactNode[] = [];
  const re = /(#.*$)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|(\b\d+(?:\.\d+)?\b)|(\b[A-Za-z_]\w*(?=\())|([A-Za-z_]\w*)|(\s+)|(.)/g;
  let m: RegExpExecArray | null;
  let k = 0;
  while ((m = re.exec(line))) {
    const [tok] = m;
    if (m[1]) out.push(<span key={k++} className="text-muted italic">{tok}</span>);
    else if (m[2]) out.push(<span key={k++} className="text-emerald">{tok}</span>);
    else if (m[3]) out.push(<span key={k++} className="text-amber">{tok}</span>);
    else if (m[4]) out.push(<span key={k++} className="text-cyan">{tok}</span>);
    else if (m[5] && (PY_KEYWORDS.lastIndex = 0, PY_KEYWORDS.test(tok))) out.push(<span key={k++} className="text-violet">{tok}</span>);
    else out.push(<span key={k++}>{tok}</span>);
  }
  return out;
}

export function CodeBlock({ code, language = 'python', activeLine, title, maxHeight = '28rem' }: { code: string; language?: 'python' | 'pseudo' | 'text'; activeLine?: number; title?: ReactNode; maxHeight?: string }) {
  const lines = code.replace(/\n$/, '').split('\n');
  return (
    <div className="overflow-hidden rounded-xl border border-line bg-bg2">
      <div className="flex items-center justify-between border-b border-line px-3 py-1.5">
        <span className="text-xs font-medium text-muted">{title ?? language}</span>
        <CopyButton text={code} />
      </div>
      <pre className="overflow-auto p-2 text-[12.5px] leading-relaxed scrollbar-thin" style={{ maxHeight }}>
        <code className="font-mono">
          {lines.map((l, i) => (
            <div key={i} className={cx('flex rounded px-1', activeLine === i + 1 && 'bg-violet/15 ring-1 ring-violet/40')}>
              <span className="mr-3 w-6 shrink-0 select-none text-right text-muted/60">{i + 1}</span>
              <span className="whitespace-pre">{language === 'python' ? highlightPython(l) : l || ' '}</span>
            </div>
          ))}
        </code>
      </pre>
    </div>
  );
}

export function KeyValue({ data }: { data: Record<string, unknown> }) {
  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
      {Object.entries(data).map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="font-mono text-muted">{k}</dt>
          <dd className="min-w-0 break-words font-mono">{formatValue(v)}</dd>
        </div>
      ))}
    </dl>
  );
}

export function formatValue(v: unknown): string {
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : fmt(v, 4);
  if (Array.isArray(v)) return `[${v.slice(0, 12).map((x) => formatValue(x)).join(', ')}${v.length > 12 ? ', …' : ''}]`;
  if (v && typeof v === 'object') return JSON.stringify(v).slice(0, 200);
  return String(v);
}

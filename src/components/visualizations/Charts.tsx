import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';

const PALETTE = ['var(--violet)', 'var(--cyan)', 'var(--emerald)', 'var(--amber)', 'var(--coral)'];

/** Line chart for training curves and other series. `series` maps a name to its y-values (x = index + xOffset). */
export function SeriesChart({ series, xLabel = 'epoch', yLabel, height = 220, xOffset = 1, digits = 4 }: { series: Record<string, number[]>; xLabel?: string; yLabel?: string; height?: number; xOffset?: number; digits?: number }) {
  const names = Object.keys(series);
  const len = Math.max(0, ...names.map((n) => series[n].length));
  const data = Array.from({ length: len }, (_, i) => {
    const row: Record<string, number> = { x: i + xOffset };
    for (const n of names) if (series[n][i] !== undefined && Number.isFinite(series[n][i])) row[n] = series[n][i];
    return row;
  });
  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 18, left: 4 }}>
          <CartesianGrid stroke="var(--line)" strokeDasharray="3 3" />
          <XAxis dataKey="x" stroke="var(--muted)" fontSize={11} label={{ value: xLabel, position: 'insideBottom', offset: -10, fill: 'var(--muted)', fontSize: 11 }} />
          <YAxis stroke="var(--muted)" fontSize={11} width={48} tickFormatter={(v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2))} label={yLabel ? { value: yLabel, angle: -90, position: 'insideLeft', fill: 'var(--muted)', fontSize: 11 } : undefined} />
          <Tooltip contentStyle={{ background: 'var(--card)', border: '1px solid var(--line)', borderRadius: 8, fontSize: 12 }} formatter={(v) => (typeof v === 'number' ? v.toFixed(digits) : String(v))} />
          {names.length > 1 && <Legend wrapperStyle={{ fontSize: 12 }} />}
          {names.map((n, i) => (
            <Line key={n} type="monotone" dataKey={n} stroke={PALETTE[i % PALETTE.length]} dot={len < 30} strokeWidth={2} isAnimationActive={false} />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

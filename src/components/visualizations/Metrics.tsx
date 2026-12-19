import type { ClassificationReport, ConfusionMatrix } from '../../engines/evaluation';
import { cx } from '../common/ui';

/** Confusion matrix: rows = actual, columns = predicted. Diagonal cells are correct predictions. */
export function ConfusionMatrixView({ cm, onCellClick, selected }: { cm: ConfusionMatrix; onCellClick?: (actual: number, predicted: number) => void; selected?: [number, number] | null }) {
  const max = Math.max(1, ...cm.matrix.flat());
  return (
    <div className="overflow-auto">
      <table className="border-separate border-spacing-1 text-sm">
        <thead>
          <tr>
            <th className="p-1 text-[10px] font-medium text-muted">actual ↓ / predicted →</th>
            {cm.labels.map((l) => (
              <th key={l} className="max-w-[7rem] truncate p-1 text-xs font-semibold" title={l}>
                {l}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {cm.matrix.map((row, i) => (
            <tr key={i}>
              <th className="max-w-[7rem] truncate pr-2 text-right text-xs font-semibold" title={cm.labels[i]}>
                {cm.labels[i]}
              </th>
              {row.map((v, j) => {
                const diag = i === j;
                const a = v / max;
                const isSel = selected && selected[0] === i && selected[1] === j;
                return (
                  <td
                    key={j}
                    onClick={onCellClick ? () => onCellClick(i, j) : undefined}
                    className={cx('h-12 min-w-12 rounded-lg text-center font-mono font-semibold tabular-nums', onCellClick && 'cursor-pointer hover:ring-1 hover:ring-cyan', isSel && 'ring-2 ring-cyan')}
                    style={{ background: v === 0 ? 'var(--card2)' : `color-mix(in srgb, var(${diag ? '--emerald' : '--coral'}) ${Math.round(15 + a * 65)}%, transparent)` }}
                    title={`${v} sample(s): actual ${cm.labels[i]}, predicted ${cm.labels[j]}`}
                  >
                    {v}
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

const pct = (x: number) => (Number.isFinite(x) ? x.toFixed(3) : '—');

export function MetricsTable({ report }: { report: ClassificationReport }) {
  return (
    <div className="overflow-auto">
      <table className="w-full min-w-[28rem] text-sm">
        <thead className="text-left text-xs text-muted">
          <tr>
            <th className="p-1.5">Class</th>
            <th className="p-1.5 text-right">Precision</th>
            <th className="p-1.5 text-right">Recall</th>
            <th className="p-1.5 text-right">F1</th>
            <th className="p-1.5 text-right">Support</th>
          </tr>
        </thead>
        <tbody className="font-mono">
          {report.perClass.map((c) => (
            <tr key={c.label} className="border-t border-line">
              <td className="p-1.5 font-sans font-medium">{c.label}</td>
              <td className="p-1.5 text-right">{pct(c.precision)}</td>
              <td className="p-1.5 text-right">{pct(c.recall)}</td>
              <td className="p-1.5 text-right">{pct(c.f1)}</td>
              <td className="p-1.5 text-right">{c.support}</td>
            </tr>
          ))}
          {(['macro', 'weighted', 'micro'] as const).map((k) => (
            <tr key={k} className="border-t border-line bg-card2/50">
              <td className="p-1.5 font-sans text-muted">{k} avg</td>
              <td className="p-1.5 text-right">{pct(report[k].precision)}</td>
              <td className="p-1.5 text-right">{pct(report[k].recall)}</td>
              <td className="p-1.5 text-right">{pct(report[k].f1)}</td>
              <td className="p-1.5 text-right">{report.total}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-1 text-xs text-muted">Accuracy = {pct(report.accuracy)} on {report.total} test sample(s). Undefined precision/recall (no predictions or no support) is reported as 0, matching scikit-learn's zero_division=0.</p>
    </div>
  );
}

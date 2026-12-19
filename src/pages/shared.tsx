import { useEffect, useState } from 'react';
import { useGuide } from '../stores/guide';
import { cx } from '../components/common/ui';
export { FileDrop, MAX_UPLOAD_BYTES } from '../components/common/FileDrop';
import { runModel as runModelImport } from '../models/loaders/transformers';

/** Publish a fact about the current simulation so LinguaGuide can explain it deterministically. */
export function usePublishFact(key: string, value: string | null | undefined): void {
  const setFact = useGuide((s) => s.setFact);
  useEffect(() => {
    if (value) setFact(key, value);
  }, [key, value, setFact]);
}

/** Debounce a fast-changing value (e.g. textarea input) before running heavier engines. */
export function useDebounced<T>(value: T, ms = 250): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

/** Small labelled arrow-free flow of stages used in several diagrams. */
export function FlowStrip({ items, active }: { items: string[]; active?: number | string[] }) {
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {items.map((it, i) => {
        const on = Array.isArray(active) ? active.includes(it) : active === i;
        return (
          <div key={it} className="flex items-center gap-1.5">
            <span className={cx('rounded-lg border px-2.5 py-1 text-xs font-medium transition', on ? 'border-violet bg-violet/15 text-fg shadow-[0_0_0_3px] shadow-violet/15' : 'border-line bg-card2 text-muted')}>{it}</span>
            {i < items.length - 1 && <span className="text-muted" aria-hidden>→</span>}
          </div>
        );
      })}
    </div>
  );
}

/** Run an optional pretrained model on demand (never automatically). Returns state for loading, result and error. */
export function useModelRunner<T>(id: Parameters<typeof runModelImport>[0]) {
  const [state, setState] = useState<{ busy: boolean; result: T | null; error: string; ms: number }>({ busy: false, result: null, error: '', ms: 0 });
  const run = async (input: unknown, opts?: Record<string, unknown>) => {
    setState((s) => ({ ...s, busy: true, error: '' }));
    const t0 = performance.now();
    try {
      const result = await runModelImport<T>(id, input, opts);
      setState({ busy: false, result, error: '', ms: performance.now() - t0 });
    } catch (e) {
      setState({ busy: false, result: null, error: (e as Error).message || 'Model failed to run.', ms: 0 });
    }
  };
  return { ...state, run };
}

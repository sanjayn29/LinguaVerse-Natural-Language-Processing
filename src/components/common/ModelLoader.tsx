import { Download, Cpu, AlertTriangle, CheckCircle2 } from 'lucide-react';
import { MODELS, loadModel, browserSupport } from '../../models/loaders/transformers';
import { useLab } from '../../stores/lab';
import { Button, cx } from './ui';

/** Explicit opt-in loader for an optional pretrained model, with size, progress, and failure handling. */
export function ModelLoader({ id, compact }: { id: keyof typeof MODELS; compact?: boolean }) {
  const spec = MODELS[id];
  const state = useLab((s) => s.models[id]);
  const status = state?.status ?? 'idle';
  const support = browserSupport();
  return (
    <div className={cx('rounded-xl border p-3 text-sm', status === 'ready' ? 'border-emerald/40 bg-emerald/5' : status === 'error' ? 'border-coral/40 bg-coral/5' : 'border-violet/30 bg-violet/5')}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <Cpu className="h-4 w-4 shrink-0 text-violet" />
          <div className="min-w-0">
            <div className="font-semibold">Optional pretrained model: {spec.label}</div>
            {!compact && (
              <div className="text-xs text-muted">
                ≈{spec.approxMB} MB one-time download from the Hugging Face Hub (cached by your browser afterwards; runs locally via WebAssembly). {spec.note}
              </div>
            )}
          </div>
        </div>
        {status === 'idle' && (
          <Button size="sm" variant="primary" disabled={!support.ok} onClick={() => loadModel(id).catch(() => undefined)}>
            <Download className="h-3.5 w-3.5" /> Load (~{spec.approxMB} MB)
          </Button>
        )}
        {status === 'ready' && (
          <span className="inline-flex items-center gap-1 text-xs text-emerald">
            <CheckCircle2 className="h-4 w-4" /> Loaded
          </span>
        )}
        {status === 'error' && (
          <Button size="sm" onClick={() => loadModel(id).catch(() => undefined)}>
            Retry
          </Button>
        )}
      </div>
      {status === 'loading' && (
        <div className="mt-2">
          <div className="h-2 overflow-hidden rounded-full bg-line">
            <div className="h-full bg-violet transition-all" style={{ width: `${Math.round((state?.progress ?? 0) * 100)}%` }} />
          </div>
          <div className="mt-1 font-mono text-xs text-muted">
            {((state?.loadedBytes ?? 0) / 1e6).toFixed(1)} MB downloaded · {Math.round((state?.progress ?? 0) * 100)}%
          </div>
        </div>
      )}
      {status === 'error' && (
        <div className="mt-2 flex items-start gap-1.5 text-xs text-coral">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5" /> {state?.error}. The classical in-browser methods on this page keep working without the model.
        </div>
      )}
      {!support.ok && <div className="mt-2 text-xs text-coral">{support.reason}</div>}
    </div>
  );
}

export function useModelReady(id: keyof typeof MODELS): boolean {
  return useLab((s) => s.models[id]?.status === 'ready');
}

import { useRef, useState, type ReactNode, type KeyboardEvent } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { ChevronLeft, ChevronRight, Maximize2, Minimize2, Pause, Play, RotateCcw, Volume2, VolumeX, Clapperboard } from 'lucide-react';
import type { TraceStep } from '../../types/trace';
import { useTheater, type TheaterController } from './useTheater';
import { useSettings } from '../../stores/settings';
import { cx, Badge } from '../common/ui';
import { KeyValue } from '../common/viz';
import { useModuleCtx } from '../common/ModuleContext';

export interface ConceptTheaterProps<S> {
  title: ReactNode;
  trace: TraceStep<S>[];
  render: (step: TraceStep<S>, index: number, ctl: TheaterController) => ReactNode;
  subtitle?: ReactNode;
  badge?: ReactNode;
  autoPlay?: boolean;
  onComplete?: () => void;
  minHeight?: string;
  showVariables?: boolean;
}

export const SPEEDS = [0.25, 0.5, 1, 1.5, 2, 3];

export function TheaterControls({ ctl, compact }: { ctl: TheaterController; compact?: boolean }) {
  const narration = useSettings((s) => s.narration);
  const setSettings = useSettings((s) => s.set);
  const btn = 'inline-flex h-8 w-8 items-center justify-center rounded-lg border border-line bg-card2 text-fg hover:border-violet/60 disabled:opacity-40';
  return (
    <div className="flex flex-wrap items-center gap-2">
      <button className={btn} onClick={ctl.prev} disabled={ctl.index === 0} aria-label="Previous step">
        <ChevronLeft className="h-4 w-4" />
      </button>
      <button className={cx(btn, 'w-10 bg-violet text-white border-violet')} onClick={ctl.toggle} aria-label={ctl.playing ? 'Pause' : 'Play'}>
        {ctl.playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
      </button>
      <button className={btn} onClick={ctl.next} disabled={ctl.index >= ctl.total - 1} aria-label="Next step">
        <ChevronRight className="h-4 w-4" />
      </button>
      <button className={btn} onClick={ctl.replay} aria-label="Replay">
        <RotateCcw className="h-4 w-4" />
      </button>
      <input
        type="range"
        aria-label="Timeline"
        min={0}
        max={Math.max(0, ctl.total - 1)}
        value={ctl.index}
        onChange={(e) => ctl.seek(Number(e.target.value))}
        className={cx('min-w-[6rem] flex-1', compact && 'max-w-[10rem]')}
      />
      <span className="font-mono text-xs tabular-nums text-muted">
        {ctl.index + 1}/{ctl.total}
      </span>
      <select aria-label="Animation speed" value={ctl.speed} onChange={(e) => ctl.setSpeed(Number(e.target.value))} className="rounded-lg border border-line bg-card2 px-1.5 py-1 text-xs">
        {SPEEDS.map((s) => (
          <option key={s} value={s}>
            {s}×
          </option>
        ))}
      </select>
      <button className={btn} onClick={() => setSettings({ narration: !narration })} aria-label={narration ? 'Disable narration' : 'Enable narration'} title="Browser text-to-speech narration">
        {narration ? <Volume2 className="h-4 w-4 text-violet" /> : <VolumeX className="h-4 w-4" />}
      </button>
    </div>
  );
}

/** NLP Concept Theater — an interactive "video player" driven entirely by an engine execution trace. */
export function ConceptTheater<S>({ title, trace, render, subtitle, badge, autoPlay, onComplete, minHeight = '18rem', showVariables = true }: ConceptTheaterProps<S>) {
  const mod = useModuleCtx();
  const ctl = useTheater(trace, {
    autoPlay,
    onComplete: () => {
      mod?.completeStage('watch');
      onComplete?.();
    },
  });
  const ref = useRef<HTMLDivElement>(null);
  const [fs, setFs] = useState(false);
  const step = ctl.step;

  const toggleFs = async () => {
    try {
      if (!document.fullscreenElement) {
        await ref.current?.requestFullscreen();
        setFs(true);
      } else {
        await document.exitFullscreen();
        setFs(false);
      }
    } catch {
      setFs((f) => !f); // fallback: CSS "fullscreen"
    }
  };

  const onKey = (e: KeyboardEvent) => {
    if ((e.target as HTMLElement).tagName === 'INPUT' || (e.target as HTMLElement).tagName === 'TEXTAREA' || (e.target as HTMLElement).tagName === 'SELECT') return;
    if (e.key === ' ' || e.key === 'k') {
      e.preventDefault();
      ctl.toggle();
    } else if (e.key === 'ArrowRight') ctl.next();
    else if (e.key === 'ArrowLeft') ctl.prev();
    else if (e.key === 'Home') ctl.seek(0);
    else if (e.key === 'End') ctl.seek(ctl.total - 1);
    else if (e.key === 'f') toggleFs();
  };

  if (!trace.length || !step) return <div className="card p-6 text-sm text-muted">Nothing to animate yet — provide some input.</div>;

  return (
    <div
      ref={ref}
      tabIndex={0}
      onKeyDown={onKey}
      aria-label="Concept Theater. Space to play or pause, arrow keys to step, F for fullscreen."
      className={cx('card flex flex-col overflow-hidden outline-none focus-visible:ring-2 focus-visible:ring-violet', fs && 'fixed inset-0 z-50 rounded-none bg-bg')}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line bg-card2/60 px-4 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <Clapperboard className="h-4 w-4 shrink-0 text-violet" aria-hidden />
          <div className="min-w-0">
            <div className="truncate font-display text-sm font-semibold">{title}</div>
            {subtitle && <div className="truncate text-xs text-muted">{subtitle}</div>}
          </div>
          {badge}
        </div>
        <button onClick={toggleFs} className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-line bg-card2" aria-label={fs ? 'Exit fullscreen' : 'Fullscreen'}>
          {fs ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
        </button>
      </div>

      {/* step indicators */}
      <div className="flex gap-1 overflow-x-auto px-4 pt-3 scrollbar-thin" role="tablist" aria-label="Steps">
        {trace.map((s, i) => (
          <button
            key={i}
            role="tab"
            aria-selected={i === ctl.index}
            title={s.title}
            onClick={() => ctl.seek(i)}
            className={cx('h-1.5 min-w-[10px] flex-1 rounded-full transition-colors', i < ctl.index ? 'bg-violet/60' : i === ctl.index ? 'bg-violet' : 'bg-line')}
          />
        ))}
      </div>

      <div className={cx('grid flex-1 gap-4 p-4', showVariables ? 'lg:grid-cols-[1fr_17rem]' : '')}>
        <div className="min-w-0 bg-grid rounded-xl border border-line/60 p-3" style={{ minHeight: fs ? '60vh' : minHeight }}>
          <AnimatePresence mode="wait">
            <motion.div key={ctl.index} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }} transition={{ duration: 0.25 }}>
              {render(step, ctl.index, ctl)}
            </motion.div>
          </AnimatePresence>
        </div>
        {showVariables && (
          <aside className="flex min-w-0 flex-col gap-3 text-sm" aria-live="polite">
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wide text-muted">Step {ctl.index + 1}</div>
              <div className="font-display text-base font-semibold">{step.title}</div>
            </div>
            <p className="leading-relaxed text-muted">{step.explanation}</p>
            {step.operation && (
              <div className="rounded-lg border border-violet/30 bg-violet/5 p-2 font-mono text-xs break-words">{step.operation}</div>
            )}
            {step.decision && <div className="rounded-lg border border-emerald/30 bg-emerald/5 p-2 text-xs">{step.decision}</div>}
            {step.variables && Object.keys(step.variables).length > 0 && (
              <div className="rounded-lg border border-line bg-card2 p-2">
                <div className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-muted">Variables</div>
                <KeyValue data={step.variables} />
              </div>
            )}
            {step.activeComponents && step.activeComponents.length > 0 && (
              <div className="flex flex-wrap gap-1">
                {step.activeComponents.map((c) => (
                  <Badge key={c} tone="violet">
                    {c}
                  </Badge>
                ))}
              </div>
            )}
          </aside>
        )}
      </div>

      <div className="border-t border-line bg-card2/60 px-4 py-2.5">
        <TheaterControls ctl={ctl} />
      </div>
    </div>
  );
}

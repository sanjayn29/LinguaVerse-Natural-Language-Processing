import { useState, type ReactNode } from 'react';
import type { TraceStep } from '../../types/trace';
import { useTheater } from '../concept-theater/useTheater';
import { TheaterControls } from '../concept-theater/ConceptTheater';
import { CodeBlock, KeyValue, Tex, formatValue } from '../common/viz';
import { Callout, Tabs } from '../common/ui';
import { useModuleCtx } from '../common/ModuleContext';

export interface CodeSpec {
  pseudocode: string;
  python: string;
  formulas?: Array<{ label: string; tex: string; note?: string }>;
  dependencies?: string;
}

/**
 * Interactive Code Execution Studio (three panels).
 * Left: pseudocode (active line synced to the engine trace), Python, formulas.
 * Center: visualization of the current trace step. Right: variable inspector.
 * The Python code is shown for study and copying; it is NOT executed in the browser.
 */
export function CodeStudio<S>({ trace, render, code }: { trace: TraceStep<S>[]; render: (step: TraceStep<S>, index: number) => ReactNode; code: CodeSpec }) {
  const mod = useModuleCtx();
  const ctl = useTheater(trace, { onComplete: () => mod?.completeStage('code') });
  const [tab, setTab] = useState<'pseudo' | 'python' | 'math'>('pseudo');
  const step = ctl.step;
  return (
    <div className="flex flex-col gap-3">
      <Callout kind="info" title="Code visualization, not Python execution">
        The center panel replays a trace produced by the TypeScript engine running in your browser. Pseudocode lines are highlighted from that trace. The Python code is a faithful reference implementation to copy and run locally{code.dependencies ? <> (requires <code className="font-mono">{code.dependencies}</code>)</> : null} — it is not executed here.
      </Callout>
      <div className="grid gap-3 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)_minmax(0,0.8fr)]">
        <div className="card flex min-w-0 flex-col gap-2 p-3">
          <Tabs size="sm" value={tab} onChange={setTab} tabs={[{ id: 'pseudo', label: 'Pseudocode' }, { id: 'python', label: 'Python' }, { id: 'math', label: 'Formula' }]} />
          {tab === 'pseudo' && <CodeBlock code={code.pseudocode} language="pseudo" activeLine={step?.codeLine} title="Algorithm (synced to trace)" />}
          {tab === 'python' && <CodeBlock code={code.python} language="python" title="Python reference implementation" />}
          {tab === 'math' && (
            <div className="flex flex-col gap-3 p-1">
              {(code.formulas ?? []).map((f) => (
                <div key={f.label} className="rounded-lg border border-line bg-card2 p-2">
                  <div className="text-xs font-semibold text-muted">{f.label}</div>
                  <Tex tex={f.tex} block />
                  {f.note && <div className="text-xs text-muted">{f.note}</div>}
                </div>
              ))}
              {!code.formulas?.length && <div className="text-sm text-muted">No formula for this algorithm.</div>}
            </div>
          )}
        </div>
        <div className="card flex min-w-0 flex-col gap-2 p-3">
          <div className="text-xs font-semibold uppercase tracking-wide text-muted">Live simulation · {step?.title}</div>
          <div className="min-h-[16rem] rounded-xl border border-line/60 bg-grid p-2">{step && render(step, ctl.index)}</div>
          <TheaterControls ctl={ctl} compact />
        </div>
        <div className="card flex min-w-0 flex-col gap-3 p-3 text-sm">
          <div className="text-xs font-semibold uppercase tracking-wide text-muted">Variable inspector</div>
          {step?.variables ? <KeyValue data={step.variables} /> : <div className="text-xs text-muted">No variables at this step.</div>}
          {step?.operation && (
            <div>
              <div className="text-xs font-semibold text-muted">Calculation</div>
              <div className="mt-1 break-words rounded-md bg-card2 p-2 font-mono text-xs">{step.operation}</div>
            </div>
          )}
          {step?.decision && (
            <div>
              <div className="text-xs font-semibold text-muted">Decision</div>
              <div className="mt-1 text-xs">{step.decision}</div>
            </div>
          )}
          <div>
            <div className="text-xs font-semibold text-muted">Explanation</div>
            <p className="mt-1 text-xs leading-relaxed text-muted">{step?.explanation}</p>
          </div>
          {step?.output !== undefined && (
            <div>
              <div className="text-xs font-semibold text-muted">Final output</div>
              <div className="mt-1 break-words rounded-md bg-emerald/10 p-2 font-mono text-xs">{formatValue(step.output)}</div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

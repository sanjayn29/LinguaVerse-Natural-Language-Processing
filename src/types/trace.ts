/**
 * Structured execution trace produced by every simulation engine.
 * The Concept Theater and Code Studio consume these steps; nothing in the
 * animation layer computes results on its own.
 */
export interface TraceStep<S = unknown> {
  /** 0-based step index */
  step: number;
  /** Short label shown on the timeline */
  title: string;
  /** Input to the algorithm at this step */
  input?: unknown;
  /** State before this step was applied */
  previous?: S;
  /** State after this step was applied */
  current: S;
  /** Indices or literal tokens that are the focus of the step */
  activeTokens?: Array<number | string>;
  /** Names of diagram components that should be highlighted */
  activeComponents?: string[];
  /** Mathematical operation performed (plain text or KaTeX) */
  operation?: string;
  /** Algorithm decision taken in this step */
  decision?: string;
  /** Any intermediate result worth inspecting */
  intermediate?: unknown;
  /** Human readable explanation of the step */
  explanation: string;
  /** Final output (normally only on the last step) */
  output?: unknown;
  /** Metrics calculated at this step */
  metrics?: Record<string, number>;
  /** 1-based pseudocode line that is active during this step */
  codeLine?: number;
  /** Variables shown in the variable inspector */
  variables?: Record<string, unknown>;
}

export type Trace<S = unknown> = TraceStep<S>[];

export function makeTracer<S>() {
  const steps: TraceStep<S>[] = [];
  return {
    push(step: Omit<TraceStep<S>, 'step'>) {
      steps.push({ ...step, step: steps.length });
    },
    steps,
  };
}

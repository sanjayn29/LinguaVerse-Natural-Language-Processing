import { useCallback, useEffect, useRef, useState } from 'react';
import type { TraceStep } from '../../types/trace';
import { useSettings } from '../../stores/settings';
import { useGuide } from '../../stores/guide';

export interface TheaterController {
  index: number;
  step: TraceStep | undefined;
  playing: boolean;
  speed: number;
  total: number;
  play: () => void;
  pause: () => void;
  toggle: () => void;
  next: () => void;
  prev: () => void;
  seek: (i: number) => void;
  replay: () => void;
  setSpeed: (s: number) => void;
}

/** Animation controller that consumes an execution trace. All visual state is derived from trace[index]. */
export function useTheater<S>(trace: TraceStep<S>[], opts: { autoPlay?: boolean; publish?: boolean; onComplete?: () => void } = {}): TheaterController & { step: TraceStep<S> | undefined } {
  const globalSpeed = useSettings((s) => s.animationSpeed);
  const narration = useSettings((s) => s.narration);
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(!!opts.autoPlay);
  const [speed, setSpeed] = useState(globalSpeed);
  const total = trace.length;
  const completeRef = useRef(opts.onComplete);
  completeRef.current = opts.onComplete;
  const setStep = useGuide((s) => s.setStep);

  // reset when a new trace arrives
  const traceRef = useRef(trace);
  useEffect(() => {
    if (traceRef.current !== trace) {
      traceRef.current = trace;
      setIndex(0);
    }
  }, [trace]);

  useEffect(() => setSpeed(globalSpeed), [globalSpeed]);

  useEffect(() => {
    if (!playing) return;
    if (index >= total - 1) {
      setPlaying(false);
      completeRef.current?.();
      return;
    }
    const id = window.setTimeout(() => setIndex((i) => Math.min(total - 1, i + 1)), 1700 / speed);
    return () => window.clearTimeout(id);
  }, [playing, index, total, speed]);

  const step = trace[Math.min(index, Math.max(0, total - 1))];

  useEffect(() => {
    if (opts.publish !== false && step) setStep(step as TraceStep);
  }, [step, setStep, opts.publish]);

  useEffect(() => {
    if (index === total - 1 && total > 0) completeRef.current?.();
  }, [index, total]);

  useEffect(() => {
    if (!narration || !step || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(`${step.title}. ${step.explanation}`);
    u.rate = Math.min(1.6, Math.max(0.7, speed));
    window.speechSynthesis.speak(u);
    return () => window.speechSynthesis.cancel();
  }, [step, narration, speed]);

  const seek = useCallback((i: number) => setIndex(Math.max(0, Math.min(total - 1, i))), [total]);
  return {
    index,
    step,
    playing,
    speed,
    total,
    play: () => {
      if (index >= total - 1) setIndex(0);
      setPlaying(true);
    },
    pause: () => setPlaying(false),
    toggle: () => {
      if (playing) setPlaying(false);
      else {
        if (index >= total - 1) setIndex(0);
        setPlaying(true);
      }
    },
    next: () => seek(index + 1),
    prev: () => seek(index - 1),
    seek,
    replay: () => {
      setIndex(0);
      setPlaying(true);
    },
    setSpeed,
  };
}

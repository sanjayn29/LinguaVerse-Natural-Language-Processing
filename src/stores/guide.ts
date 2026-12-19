import { create } from 'zustand';
import type { TraceStep } from '../types/trace';

/** Shared context that experiments publish so LinguaGuide can explain the CURRENT simulation state deterministically. */
interface GuideState {
  module: string | null;
  step: TraceStep | null;
  facts: Record<string, string>;
  setModule: (m: string | null) => void;
  setStep: (s: TraceStep | null) => void;
  setFact: (key: string, value: string) => void;
}

export const useGuide = create<GuideState>()((set) => ({
  module: null,
  step: null,
  facts: {},
  setModule: (module) => set((s) => (s.module === module ? s : { module, step: null, facts: {} })),
  setStep: (step) => set({ step }),
  setFact: (key, value) => set((s) => (s.facts[key] === value ? s : { facts: { ...s.facts, [key]: value } })),
}));

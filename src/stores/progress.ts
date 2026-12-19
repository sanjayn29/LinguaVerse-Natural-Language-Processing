import { create } from 'zustand';
import { persist } from 'zustand/middleware';

export type Stage = 'understand' | 'watch' | 'experiment' | 'code' | 'analyze' | 'practice';
export const STAGES: Stage[] = ['understand', 'watch', 'experiment', 'code', 'analyze', 'practice'];

export interface AssessmentRecord {
  id: string;
  date: string;
  scope: string; // module slug or 'final' / 'custom'
  difficulty: string;
  total: number;
  correct: number;
  percentage: number;
  byModule: Record<string, { correct: number; total: number }>;
}

interface ProgressState {
  stages: Record<string, Stage[]>; // module slug → completed stages
  experiments: string[]; // completed experiment ids "module:experiment"
  practiceScores: Record<string, { correct: number; total: number }>;
  assessments: AssessmentRecord[];
  recent: Array<{ slug: string; at: number }>;
  learningSeconds: number;
  activeDays: string[]; // YYYY-MM-DD
  completeStage: (slug: string, stage: Stage) => void;
  completeExperiment: (id: string) => void;
  recordPractice: (slug: string, correct: number, total: number) => void;
  addAssessment: (r: AssessmentRecord) => void;
  visit: (slug: string) => void;
  tick: (seconds: number) => void;
  importState: (s: Partial<ProgressState>) => void;
  reset: () => void;
}

const today = () => new Date().toISOString().slice(0, 10);

const initial = {
  stages: {} as Record<string, Stage[]>,
  experiments: [] as string[],
  practiceScores: {} as Record<string, { correct: number; total: number }>,
  assessments: [] as AssessmentRecord[],
  recent: [] as Array<{ slug: string; at: number }>,
  learningSeconds: 0,
  activeDays: [] as string[],
};

export const useProgress = create<ProgressState>()(
  persist(
    (set) => ({
      ...initial,
      completeStage: (slug, stage) =>
        set((s) => {
          const cur = s.stages[slug] ?? [];
          if (cur.includes(stage)) return s;
          return { stages: { ...s.stages, [slug]: [...cur, stage] } };
        }),
      completeExperiment: (id) => set((s) => (s.experiments.includes(id) ? s : { experiments: [...s.experiments, id] })),
      recordPractice: (slug, correct, total) =>
        set((s) => {
          const prev = s.practiceScores[slug];
          const best = !prev || correct / total > prev.correct / prev.total ? { correct, total } : prev;
          return { practiceScores: { ...s.practiceScores, [slug]: best } };
        }),
      addAssessment: (r) => set((s) => ({ assessments: [r, ...s.assessments].slice(0, 100) })),
      visit: (slug) =>
        set((s) => ({
          recent: [{ slug, at: Date.now() }, ...s.recent.filter((r) => r.slug !== slug)].slice(0, 12),
          activeDays: s.activeDays.includes(today()) ? s.activeDays : [...s.activeDays, today()].slice(-400),
        })),
      tick: (seconds) => set((s) => ({ learningSeconds: s.learningSeconds + seconds, activeDays: s.activeDays.includes(today()) ? s.activeDays : [...s.activeDays, today()].slice(-400) })),
      importState: (p) => set(() => ({ ...initial, ...p })),
      reset: () => set(() => ({ ...initial })),
    }),
    { name: 'linguaverse-progress', partialize: ({ completeStage: _a, completeExperiment: _b, recordPractice: _c, addAssessment: _d, visit: _e, tick: _f, importState: _g, reset: _h, ...rest }) => rest },
  ),
);

/** Consecutive days (ending today or yesterday) with learning activity. */
export function computeStreak(days: string[]): number {
  const set = new Set(days);
  const d = new Date();
  if (!set.has(d.toISOString().slice(0, 10))) d.setDate(d.getDate() - 1);
  let streak = 0;
  while (set.has(d.toISOString().slice(0, 10))) {
    streak++;
    d.setDate(d.getDate() - 1);
  }
  return streak;
}

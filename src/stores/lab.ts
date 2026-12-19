import { create } from 'zustand';

export type ModelStatus = 'idle' | 'loading' | 'ready' | 'error';

interface LabState {
  models: Record<string, { status: ModelStatus; progress: number; loadedBytes: number; error?: string }>;
  setModel: (id: string, p: Partial<LabState['models'][string]>) => void;
}

export const useLab = create<LabState>()((set) => ({
  models: {},
  setModel: (id, p) =>
    set((s) => {
      const prev = s.models[id] ?? { status: 'idle' as ModelStatus, progress: 0, loadedBytes: 0 };
      return { models: { ...s.models, [id]: { ...prev, ...p } } };
    }),
}));

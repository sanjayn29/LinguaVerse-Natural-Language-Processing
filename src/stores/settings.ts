import { create } from 'zustand';
import { persist } from 'zustand/middleware';

export type Level = 'beginner' | 'intermediate' | 'advanced';

interface SettingsState {
  theme: 'dark' | 'light';
  presentation: boolean;
  reducedMotion: boolean;
  animationSpeed: number;
  narration: boolean;
  level: Level;
  sidebarCollapsed: boolean;
  guideOpen: boolean;
  facultyExamples: Array<{ id: string; module: string; title: string; text: string }>;
  toggleTheme: () => void;
  set: (p: Partial<Omit<SettingsState, 'set' | 'toggleTheme'>>) => void;
}

export const useSettings = create<SettingsState>()(
  persist(
    (set) => ({
      theme: 'dark',
      presentation: false,
      reducedMotion: typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches,
      animationSpeed: 1,
      narration: false,
      level: 'beginner',
      sidebarCollapsed: false,
      guideOpen: false,
      facultyExamples: [],
      toggleTheme: () => set((s) => ({ theme: s.theme === 'dark' ? 'light' : 'dark' })),
      set: (p) => set(p),
    }),
    { name: 'linguaverse-settings', partialize: ({ set: _s, toggleTheme: _t, guideOpen: _g, ...rest }) => rest },
  ),
);

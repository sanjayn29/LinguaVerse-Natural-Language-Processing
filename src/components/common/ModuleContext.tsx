import { createContext, useContext } from 'react';
import type { Stage } from '../../stores/progress';

export interface ModuleCtx {
  slug: string;
  completeStage: (s: Stage) => void;
}

export const ModuleContext = createContext<ModuleCtx | null>(null);

export function useModuleCtx(): ModuleCtx | null {
  return useContext(ModuleContext);
}

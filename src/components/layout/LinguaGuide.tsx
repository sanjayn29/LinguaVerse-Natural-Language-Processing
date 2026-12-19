import { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { Sparkles, X } from 'lucide-react';
import { useGuide } from '../../stores/guide';
import { useSettings } from '../../stores/settings';
import { GUIDE_ACTIONS, guideAnswer, type GuideAction } from '../../content/guide';
import { navBySlug } from '../../content/modules';
import { cx } from '../common/ui';

export function LinguaGuide() {
  const open = useSettings((s) => s.guideOpen);
  const set = useSettings((s) => s.set);
  const level = useSettings((s) => s.level);
  const { module, step, facts } = useGuide();
  const [history, setHistory] = useState<Array<{ q: string; a: string }>>([]);
  const [seed, setSeed] = useState(0);
  const ask = (a: GuideAction, label: string) => {
    setSeed((s) => s + 1);
    setHistory((h) => [...h.slice(-6), { q: label, a: guideAnswer(a, { module, step, facts, level, seed }) }]);
  };
  return (
    <>
      <button
        onClick={() => set({ guideOpen: !open })}
        className="fixed bottom-4 right-4 z-40 inline-flex items-center gap-2 rounded-full bg-violet px-4 py-2.5 text-sm font-semibold text-white shadow-lg hover:brightness-110"
        aria-expanded={open}
        aria-controls="lingua-guide"
      >
        <Sparkles className="h-4 w-4" /> LinguaGuide
      </button>
      <AnimatePresence>
        {open && (
          <motion.aside
            id="lingua-guide"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 20 }}
            className="fixed bottom-16 right-4 z-40 flex max-h-[75vh] w-[min(26rem,calc(100vw-2rem))] flex-col overflow-hidden rounded-2xl border border-line bg-card shadow-2xl"
            aria-label="LinguaGuide teaching assistant"
          >
            <div className="flex items-center justify-between border-b border-line px-4 py-3">
              <div>
                <div className="font-display font-semibold">LinguaGuide</div>
                <div className="text-xs text-muted">{module ? `Context: ${navBySlug(module)?.title}` : 'Open a module for contextual help'} · offline, deterministic</div>
              </div>
              <button onClick={() => set({ guideOpen: false })} aria-label="Close LinguaGuide">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="flex-1 space-y-3 overflow-y-auto p-4 text-sm scrollbar-thin" aria-live="polite">
              {history.length === 0 && <p className="text-muted">Pick a question below. Answers come from curated lesson content and from the simulation currently on your screen — no external AI service is used.</p>}
              {history.map((h, i) => (
                <div key={i}>
                  <div className="mb-1 text-xs font-semibold text-violet">{h.q}</div>
                  <div className="whitespace-pre-line rounded-xl bg-card2 p-3 leading-relaxed">{h.a}</div>
                </div>
              ))}
            </div>
            <div className="flex flex-wrap gap-1.5 border-t border-line p-3">
              {GUIDE_ACTIONS.map((a) => {
                const available = !a.needsFact || !!facts[a.needsFact];
                return (
                  <button
                    key={a.id}
                    onClick={() => ask(a.id, a.label)}
                    className={cx('rounded-full border px-2.5 py-1 text-xs', available ? 'border-violet/40 bg-violet/5 hover:bg-violet/15' : 'border-line text-muted')}
                    title={available ? undefined : 'Run the related experiment first for a specific answer'}
                  >
                    {a.label}
                  </button>
                );
              })}
            </div>
          </motion.aside>
        )}
      </AnimatePresence>
    </>
  );
}

import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { Layers, Play, Sparkles } from 'lucide-react';
import { ROADMAP_MODULES } from '../../content/modules';
import { useProgress, STAGES } from '../../stores/progress';
import { useSettings } from '../../stores/settings';
import { Badge, Card, cx } from '../../components/common/ui';

const PIPELINE = ['Raw text', 'Clean', 'Tokens', 'Vectors', 'Embeddings', 'Attention', 'Transformer', 'Prediction'];

function HeroPipeline() {
  const reduced = useSettings((s) => s.reducedMotion);
  const [active, setActive] = useState(0);
  useEffect(() => {
    if (reduced) return;
    const t = setInterval(() => setActive((a) => (a + 1) % PIPELINE.length), 1100);
    return () => clearInterval(t);
  }, [reduced]);
  return (
    <div className="relative mt-6 overflow-x-auto pb-2 scrollbar-thin" aria-label="NLP pipeline from raw text to prediction">
      <div className="flex min-w-max items-center gap-2">
        {PIPELINE.map((p, i) => (
          <div key={p} className="flex items-center gap-2">
            <motion.div
              animate={{ scale: active === i ? 1.08 : 1, opacity: active >= i || reduced ? 1 : 0.55 }}
              transition={{ duration: 0.35 }}
              className={cx('rounded-xl border px-3 py-2 text-sm font-medium', active === i ? 'border-violet bg-violet/20 text-fg shadow-lg shadow-violet/20' : 'border-line bg-card2 text-muted')}
            >
              {p}
            </motion.div>
            {i < PIPELINE.length - 1 && (
              <div className="relative h-px w-6 bg-line">
                {!reduced && active === i && <motion.span layoutId="pulse" className="absolute -top-1 left-0 h-2 w-2 rounded-full bg-cyan" animate={{ x: [0, 20] }} transition={{ duration: 0.9 }} />}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

export default function Overview() {
  const stages = useProgress((s) => s.stages);
  const doneStages = ROADMAP_MODULES.reduce((a, m) => a + (stages[m.slug]?.length ?? 0), 0);
  const next = ROADMAP_MODULES.find((m) => (stages[m.slug]?.length ?? 0) < STAGES.length) ?? ROADMAP_MODULES[0];
  const phases = [...new Set(ROADMAP_MODULES.map((m) => m.phase!))];

  return (
    <div className="flex flex-col gap-6">
      <section className="glass bg-grid relative overflow-hidden rounded-3xl border border-line p-6 sm:p-10">
        <div className="pointer-events-none absolute -right-24 -top-24 h-72 w-72 rounded-full bg-violet/25 blur-3xl" aria-hidden />
        <div className="pointer-events-none absolute -bottom-24 left-10 h-64 w-64 rounded-full bg-cyan/15 blur-3xl" aria-hidden />
        <Badge tone="violet">
          <Sparkles className="h-3 w-3" /> Interactive NLP Visual Learning Studio
        </Badge>
        <h1 className="relative mt-4 max-w-3xl text-balance font-display text-4xl leading-[1.06] font-bold tracking-tight sm:text-5xl xl:text-6xl">
          Discover how machines understand <span className="text-violet">human language.</span>
        </h1>
        <p className="mt-2 max-w-2xl text-lg text-muted">From Words to Intelligence. Learn natural language processing by watching algorithms run step by step, changing their parameters, and checking the math yourself.</p>
        <HeroPipeline />
        <div className="mt-6 flex flex-wrap gap-3">
          <Link to={`/${next.slug}`} className="inline-flex items-center gap-2 rounded-xl bg-violet px-5 py-2.5 font-medium text-white shadow-lg shadow-violet/30 hover:brightness-110">
            <Play className="h-4 w-4" /> {doneStages ? 'Continue' : 'Start learning'}: {next.title}
          </Link>
        </div>
      </section>

      <Card title="Learning roadmap" subtitle={`${ROADMAP_MODULES.length} modules in ${phases.length} phases. Every module follows Understand → Watch → Experiment → Code & Math → Analyze → Practice.`}>
        <div className="flex flex-col gap-5">
          {phases.map((ph) => (
            <div key={ph}>
              <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-muted">
                <Layers className="h-3.5 w-3.5" /> {ph}
              </div>
              <div className="roadmap-grid">
                {ROADMAP_MODULES.filter((m) => m.phase === ph).map((m) => {
                  const done = stages[m.slug]?.length ?? 0;
                  const Icon = m.icon;
                  return (
                    <Link key={m.slug} to={`/${m.slug}`} className="group flex min-w-0 flex-col rounded-xl border border-line bg-card2 p-4 transition hover:-translate-y-0.5 hover:border-violet/60">
                      <div className="flex items-center gap-2">
                        <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-violet/10 text-violet">
                          <Icon className="h-4 w-4" />
                        </span>
                        <div className="min-w-0">
                          <div className="text-[11px] font-mono text-muted">Module {m.num}</div>
                          <div className="text-sm leading-snug font-semibold group-hover:text-violet">{m.title}</div>
                        </div>
                      </div>
                      <p className="mt-1.5 line-clamp-2 text-xs text-muted">{m.short}</p>
                      <div className="mt-auto flex gap-0.5 pt-3" aria-label={`${done} of 6 stages complete`}>
                        {STAGES.map((s, i) => (
                          <span key={s} className={cx('h-1 flex-1 rounded-full', i < done ? 'bg-emerald' : 'bg-line')} />
                        ))}
                      </div>
                    </Link>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}

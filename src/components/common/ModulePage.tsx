import { useCallback, useMemo, useState, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { BookOpen, Clapperboard, FlaskConical, Code2, BarChart3, Target, CheckCircle2, ArrowRight, ArrowLeft, Lightbulb } from 'lucide-react';
import { navBySlug, MODULES } from '../../content/modules';
import { lessonFor } from '../../content/lessons';
import { questionsFor, pickQuestions } from '../../content/questions';
import { ANALOGIES } from '../../content/analogies';
import { useProgress, STAGES, type Stage } from '../../stores/progress';
import { useSettings, type Level } from '../../stores/settings';
import { ModuleContext } from './ModuleContext';
import { Badge, Button, Card, Tabs, cx, Select } from './ui';
import { Tex } from './viz';
import { Quiz } from '../assessments/Quiz';
import type { Difficulty } from '../../content/types';

export interface Experiment {
  id: string;
  title: string;
  description: string;
  node: ReactNode;
}

const STAGE_META: Record<Stage, { label: string; icon: typeof BookOpen }> = {
  understand: { label: 'Understand', icon: BookOpen },
  watch: { label: 'Watch', icon: Clapperboard },
  experiment: { label: 'Experiment', icon: FlaskConical },
  code: { label: 'Code & Math', icon: Code2 },
  analyze: { label: 'Analyze', icon: BarChart3 },
  practice: { label: 'Practice', icon: Target },
};

function Understand({ slug, onRead }: { slug: string; onRead: () => void }) {
  const lesson = lessonFor(slug)!;
  const level = useSettings((s) => s.level);
  const setLevel = useSettings((s) => s.set);
  const analogies = ANALOGIES.filter((a) => a.module === slug);
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_22rem]">
      <div className="flex flex-col gap-4">
        <Card>
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <p className="max-w-3xl text-base leading-relaxed">{lesson.intro}</p>
            <Tabs<Level> size="sm" value={level} onChange={(v) => setLevel({ level: v })} tabs={[{ id: 'beginner', label: 'Beginner' }, { id: 'intermediate', label: 'Intermediate' }, { id: 'advanced', label: 'Advanced' }]} />
          </div>
          <div className="rounded-xl border border-violet/30 bg-violet/5 p-3 text-sm">
            <div className="mb-1 flex items-center gap-1.5 font-semibold">
              <Lightbulb className="h-4 w-4 text-violet" /> Mathematical intuition
            </div>
            <p className="text-muted">{lesson.intuition}</p>
          </div>
        </Card>
        {lesson.sections.map((s) => (
          <Card key={s.title} title={s.title}>
            <p className="leading-relaxed text-muted">{s[level]}</p>
          </Card>
        ))}
        {lesson.formulas && (
          <Card title="Key formulas">
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              {lesson.formulas.map((f) => (
                <div key={f.label} className="rounded-xl border border-line bg-card2 p-3">
                  <div className="text-xs font-semibold text-muted">{f.label}</div>
                  <Tex tex={f.tex} block />
                </div>
              ))}
            </div>
          </Card>
        )}
        <div className="grid gap-4 md:grid-cols-2">
          <Card title="Advantages">
            <ul className="list-disc space-y-1 pl-5 text-sm text-muted">{lesson.advantages.map((a) => <li key={a}>{a}</li>)}</ul>
          </Card>
          <Card title="Limitations">
            <ul className="list-disc space-y-1 pl-5 text-sm text-muted">{lesson.limitations.map((a) => <li key={a}>{a}</li>)}</ul>
          </Card>
        </div>
        <Card title="Common misconceptions">
          <div className="grid gap-3 md:grid-cols-2">
            {lesson.misconceptions.map((m) => (
              <div key={m.myth} className="rounded-xl border border-line bg-card2 p-3 text-sm">
                <div className="text-coral">✗ {m.myth}</div>
                <div className="mt-1 text-emerald">✓ {m.fact}</div>
              </div>
            ))}
          </div>
        </Card>
        <div>
          <Button variant="primary" onClick={onRead}>
            <CheckCircle2 className="h-4 w-4" /> Mark "Understand" complete
          </Button>
        </div>
      </div>
      <div className="flex flex-col gap-4">
        <Card title="Terminology">
          <dl className="space-y-2 text-sm">
            {lesson.terminology.map(([t, d]) => (
              <div key={t}>
                <dt className="font-semibold">{t}</dt>
                <dd className="text-muted">{d}</dd>
              </div>
            ))}
          </dl>
        </Card>
        <Card title="Real-world applications">
          <ul className="space-y-1.5 text-sm">
            {lesson.applications.map((a) => (
              <li key={a} className="flex gap-2">
                <span className="text-cyan">▸</span>
                {a}
              </li>
            ))}
          </ul>
        </Card>
        {analogies.map((a) => (
          <Card key={a.concept} title={<span>{a.emoji} Analogy: {a.concept}</span>}>
            <p className="text-sm">{a.analogy}</p>
            <p className="mt-2 text-xs text-muted">
              <strong className="text-amber">Where it breaks down:</strong> {a.where}
            </p>
          </Card>
        ))}
      </div>
    </div>
  );
}

function Practice({ slug, onDone }: { slug: string; onDone: (c: number, t: number) => void }) {
  const [difficulty, setDifficulty] = useState<Difficulty | 'all'>('all');
  const [seed, setSeed] = useState(1);
  const pool = questionsFor(slug).filter((q) => difficulty === 'all' || q.difficulty === difficulty);
  const qs = useMemo(() => pickQuestions(pool, 8, seed), [pool, seed]);
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-end gap-3">
        <div className="w-48">
          <Select label="Difficulty" value={difficulty} onChange={setDifficulty} options={[{ value: 'all', label: 'All levels' }, { value: 'beginner', label: 'Beginner' }, { value: 'intermediate', label: 'Intermediate' }, { value: 'advanced', label: 'Advanced' }]} />
        </div>
        <Button onClick={() => setSeed((s) => s + 1)}>New question set</Button>
        <span className="text-sm text-muted">{pool.length} questions available for this module</span>
      </div>
      <Quiz key={`${seed}-${difficulty}`} questions={qs} onSubmit={(r) => onDone(r.correct, r.total)} />
    </div>
  );
}

export function ModulePage({ slug, watch, experiments, code, analyze }: { slug: string; watch: ReactNode; experiments: Experiment[]; code: ReactNode; analyze: ReactNode }) {
  const entry = navBySlug(slug)!;
  const [stage, setStage] = useState<Stage>('understand');
  const [expId, setExpId] = useState(experiments[0]?.id);
  const completed = useProgress((s) => s.stages[slug]) ?? [];
  const completeStageStore = useProgress((s) => s.completeStage);
  const completeExperiment = useProgress((s) => s.completeExperiment);
  const doneExperiments = useProgress((s) => s.experiments);
  const recordPractice = useProgress((s) => s.recordPractice);
  const completeStage = useCallback((s: Stage) => completeStageStore(slug, s), [completeStageStore, slug]);
  const ctx = useMemo(() => ({ slug, completeStage }), [slug, completeStage]);
  const idx = MODULES.findIndex((m) => m.slug === slug);
  const prevM = MODULES[idx - 1];
  const nextM = MODULES[idx + 1];
  const exp = experiments.find((e) => e.id === expId) ?? experiments[0];

  /** An experiment counts as completed after the student actually interacts with it (input, click, slider). */
  const onInteract = (id: string) => {
    const full = `${slug}:${id}`;
    if (!doneExperiments.includes(full)) completeExperiment(full);
    completeStage('experiment');
  };

  return (
    <ModuleContext.Provider value={ctx}>
      <div className="flex flex-col gap-5">
        <header className="flex flex-col gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-violet/15 text-violet">
              <entry.icon className="h-6 w-6" />
            </div>
            <div className="min-w-0 flex-1">
              <div className="font-mono text-xs text-muted">MODULE {entry.num} · {entry.phase}</div>
              <h1 className="font-display text-2xl font-bold sm:text-3xl">{entry.title}</h1>
            </div>
            <Badge tone={completed.length === STAGES.length ? 'emerald' : 'violet'}>
              {completed.length}/{STAGES.length} stages complete
            </Badge>
          </div>
          <div className="flex gap-1 overflow-x-auto scrollbar-thin" role="tablist" aria-label="Learning stages">
            {STAGES.map((s, i) => {
              const M = STAGE_META[s];
              const done = completed.includes(s);
              return (
                <button
                  key={s}
                  role="tab"
                  aria-selected={stage === s}
                  onClick={() => setStage(s)}
                  className={cx('flex shrink-0 items-center gap-2 rounded-xl border px-3 py-2 text-sm font-medium transition', stage === s ? 'border-violet bg-violet/10 text-fg' : 'border-line bg-card text-muted hover:text-fg')}
                >
                  <span className={cx('flex h-5 w-5 items-center justify-center rounded-full text-[10px]', done ? 'bg-emerald text-white' : 'bg-card2 ring-1 ring-line')}>{done ? '✓' : i + 1}</span>
                  <M.icon className="h-4 w-4" />
                  {M.label}
                </button>
              );
            })}
          </div>
        </header>

        {stage === 'understand' && <Understand slug={slug} onRead={() => completeStage('understand')} />}
        {stage === 'watch' && <div className="flex flex-col gap-4">{watch}</div>}
        {stage === 'experiment' && (
          <div className="flex flex-col gap-4">
            {experiments.length > 1 && (
              <Tabs value={exp.id} onChange={setExpId} tabs={experiments.map((e) => ({ id: e.id, label: <span className="flex items-center gap-1">{doneExperiments.includes(`${slug}:${e.id}`) && <CheckCircle2 className="h-3.5 w-3.5 text-emerald" />}{e.title}</span> }))} />
            )}
            <p className="text-sm text-muted">{exp.description}</p>
            <div key={exp.id} onChangeCapture={() => onInteract(exp.id)} onClickCapture={(e) => (e.target as HTMLElement).closest('button,input,select') && onInteract(exp.id)}>
              {exp.node}
            </div>
          </div>
        )}
        {stage === 'code' && code}
        {stage === 'analyze' && (
          <div onChangeCapture={() => completeStage('analyze')} onClickCapture={(e) => (e.target as HTMLElement).closest('button,input,select') && completeStage('analyze')} className="flex flex-col gap-4">
            {analyze}
          </div>
        )}
        {stage === 'practice' && (
          <Practice
            slug={slug}
            onDone={(c, t) => {
              recordPractice(slug, c, t);
              completeStage('practice');
            }}
          />
        )}

        <footer className="mt-4 flex flex-wrap justify-between gap-2 border-t border-line pt-4">
          {prevM ? (
            <Link to={`/${prevM.slug}`} className="inline-flex items-center gap-1 text-sm text-muted hover:text-fg">
              <ArrowLeft className="h-4 w-4" /> {prevM.num} {prevM.title}
            </Link>
          ) : <span />}
          {nextM ? (
            <Link to={`/${nextM.slug}`} className="inline-flex items-center gap-1 text-sm text-muted hover:text-fg">
              {nextM.num} {nextM.title} <ArrowRight className="h-4 w-4" />
            </Link>
          ) : (
            <Link to="/assessment" className="inline-flex items-center gap-1 text-sm text-muted hover:text-fg">
              Assessment Center <ArrowRight className="h-4 w-4" />
            </Link>
          )}
        </footer>
      </div>
    </ModuleContext.Provider>
  );
}

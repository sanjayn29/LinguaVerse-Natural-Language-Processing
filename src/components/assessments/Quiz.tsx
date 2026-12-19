import { useMemo, useState } from 'react';
import { CheckCircle2, XCircle, Eye, EyeOff, RotateCcw, Send } from 'lucide-react';
import type { Question } from '../../content/types';
import { gradeAll, isCorrect, displayAnswer, type AnswerValue } from './grade';
import { Badge, Button, Callout, cx, inputCls } from '../common/ui';
import { useSettings } from '../../stores/settings';
import { navBySlug } from '../../content/modules';

export interface QuizResult {
  correct: number;
  total: number;
  percentage: number;
  byModule: Record<string, { correct: number; total: number }>;
  answers: Record<string, AnswerValue>;
}

const CATEGORY_LABEL: Record<Question['category'], string> = {
  concept: 'Concept', numerical: 'Numerical', 'predict-output': 'Predict the output', scenario: 'Scenario', architecture: 'Architecture identification', tokenization: 'Tokenization challenge', calculation: 'Calculation', pipeline: 'Pipeline challenge',
};

export function QuestionCard({ q, index, value, onChange, submitted, revealable }: { q: Question; index: number; value: AnswerValue; onChange: (v: AnswerValue) => void; submitted: boolean; revealable?: boolean }) {
  const [revealed, setRevealed] = useState(false);
  const show = submitted || revealed;
  const ok = isCorrect(q, value);
  return (
    <div className={cx('rounded-xl border p-4', show ? (ok ? 'border-emerald/40 bg-emerald/5' : 'border-coral/40 bg-coral/5') : 'border-line bg-card2')}>
      <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
        <span className="font-mono text-muted">Q{index + 1}</span>
        <Badge tone="violet">{CATEGORY_LABEL[q.category]}</Badge>
        <Badge tone={q.difficulty === 'beginner' ? 'emerald' : q.difficulty === 'intermediate' ? 'amber' : 'coral'}>{q.difficulty}</Badge>
        <Badge>{navBySlug(q.module)?.title ?? q.module}</Badge>
        {show && (ok ? <CheckCircle2 className="h-4 w-4 text-emerald" aria-label="correct" /> : <XCircle className="h-4 w-4 text-coral" aria-label="incorrect" />)}
      </div>
      <p className="mb-3 whitespace-pre-line text-sm font-medium leading-relaxed">{q.prompt}</p>
      {q.type === 'mcq' && (
        <div className="grid gap-2 sm:grid-cols-2">
          {q.options!.map((o, i) => (
            <label key={i} className={cx('flex cursor-pointer items-start gap-2 rounded-lg border p-2 text-sm', value === i ? 'border-violet bg-violet/10' : 'border-line bg-card', show && i === q.answer && 'border-emerald')}>
              <input type="radio" name={q.id} disabled={submitted} checked={value === i} onChange={() => onChange(i)} className="mt-0.5 accent-[var(--violet)]" />
              <span>{o}</span>
            </label>
          ))}
        </div>
      )}
      {q.type === 'tf' && (
        <div className="flex gap-2">
          {[true, false].map((b) => (
            <label key={String(b)} className={cx('flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-1.5 text-sm', value === b ? 'border-violet bg-violet/10' : 'border-line bg-card')}>
              <input type="radio" name={q.id} disabled={submitted} checked={value === b} onChange={() => onChange(b)} className="accent-[var(--violet)]" />
              {b ? 'True' : 'False'}
            </label>
          ))}
        </div>
      )}
      {(q.type === 'numeric' || q.type === 'fill') && (
        <input
          aria-label="Your answer"
          className={cx(inputCls, 'max-w-xs font-mono')}
          inputMode={q.type === 'numeric' ? 'decimal' : 'text'}
          disabled={submitted}
          value={value === undefined ? '' : String(value)}
          onChange={(e) => onChange(e.target.value)}
          placeholder={q.type === 'numeric' ? 'Enter a number' : 'Type your answer'}
        />
      )}
      {revealable && !submitted && (
        <button className="mt-3 inline-flex items-center gap-1 text-xs text-muted hover:text-fg" onClick={() => setRevealed((r) => !r)}>
          {revealed ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />} {revealed ? 'Hide answer' : 'Reveal answer'}
        </button>
      )}
      {show && (
        <div className="mt-3 rounded-lg border border-line bg-card p-3 text-sm">
          <div>
            <span className="font-semibold">Answer:</span> <span className="font-mono">{displayAnswer(q)}</span>
          </div>
          <p className="mt-1 text-muted">{q.explanation}</p>
        </div>
      )}
    </div>
  );
}

export function Quiz({ questions, onSubmit, title }: { questions: Question[]; onSubmit?: (r: QuizResult) => void; title?: string }) {
  const [answers, setAnswers] = useState<Record<string, AnswerValue>>({});
  const [submitted, setSubmitted] = useState(false);
  const presentation = useSettings((s) => s.presentation);
  const result = useMemo(() => gradeAll(questions, answers), [questions, answers]);
  const answered = questions.filter((q) => answers[q.id] !== undefined && answers[q.id] !== '').length;

  if (!questions.length) return <Callout kind="info">No questions match this selection.</Callout>;
  return (
    <div className="flex flex-col gap-3">
      {title && <h3 className="font-display text-lg font-semibold">{title}</h3>}
      {questions.map((q, i) => (
        <QuestionCard key={q.id} q={q} index={i} value={answers[q.id]} onChange={(v) => setAnswers((a) => ({ ...a, [q.id]: v }))} submitted={submitted} revealable={presentation} />
      ))}
      <div className="sticky bottom-2 z-10 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-line glass p-3">
        <span className="text-sm text-muted">
          {submitted ? (
            <>
              Score: <strong className="text-fg">{result.correct}/{result.total}</strong> ({result.percentage.toFixed(0)}%)
            </>
          ) : (
            <>
              Answered {answered}/{questions.length}
            </>
          )}
        </span>
        {submitted ? (
          <Button
            onClick={() => {
              setAnswers({});
              setSubmitted(false);
            }}
          >
            <RotateCcw className="h-4 w-4" /> Try again
          </Button>
        ) : (
          <Button
            variant="primary"
            onClick={() => {
              setSubmitted(true);
              onSubmit?.({ ...result, answers });
            }}
          >
            <Send className="h-4 w-4" /> Submit answers
          </Button>
        )}
      </div>
    </div>
  );
}

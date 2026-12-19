import type { Question } from '../../content/types';

export type AnswerValue = number | boolean | string | undefined;

export function isCorrect(q: Question, a: AnswerValue): boolean {
  if (a === undefined || a === '') return false;
  switch (q.type) {
    case 'mcq': return a === q.answer;
    case 'tf': return a === q.answer;
    case 'numeric': {
      const n = typeof a === 'number' ? a : Number(String(a).trim());
      if (!Number.isFinite(n)) return false;
      const tol = q.tolerance ?? 1e-6;
      return Math.abs(n - (q.answer as number)) <= tol;
    }
    case 'fill': {
      const norm = String(a).trim().toLowerCase().replace(/\s+/g, ' ').replace(/[.!]$/, '');
      return (q.answer as string[]).some((x) => x.toLowerCase() === norm);
    }
  }
}

export function displayAnswer(q: Question): string {
  switch (q.type) {
    case 'mcq': return q.options?.[q.answer as number] ?? '';
    case 'tf': return q.answer ? 'True' : 'False';
    case 'numeric': return String(q.answer) + (q.tolerance ? ` (±${q.tolerance})` : '');
    case 'fill': return (q.answer as string[])[0];
  }
}

export function gradeAll(questions: Question[], answers: Record<string, AnswerValue>) {
  const byModule: Record<string, { correct: number; total: number }> = {};
  let correct = 0;
  for (const q of questions) {
    const ok = isCorrect(q, answers[q.id]);
    if (ok) correct++;
    byModule[q.module] ??= { correct: 0, total: 0 };
    byModule[q.module].total++;
    if (ok) byModule[q.module].correct++;
  }
  return { correct, total: questions.length, percentage: questions.length ? (correct / questions.length) * 100 : 0, byModule };
}

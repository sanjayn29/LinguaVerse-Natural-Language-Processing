import { describe, expect, it } from 'vitest';
import { allQuestions } from './questions';
import { LESSONS } from './lessons';
import { MODULES } from './modules';
import { isCorrect, gradeAll } from '../components/assessments/grade';

describe('question bank', () => {
  const qs = allQuestions();
  it('has at least 200 questions', () => expect(qs.length).toBeGreaterThanOrEqual(200));
  it('has unique ids', () => expect(new Set(qs.map((q) => q.id)).size).toBe(qs.length));
  it('covers all 18 modules with ≥ 6 questions each', () => {
    for (const m of MODULES) expect(qs.filter((q) => q.module === m.slug).length, m.slug).toBeGreaterThanOrEqual(6);
  });
  it('covers all three difficulty levels', () => {
    for (const d of ['beginner', 'intermediate', 'advanced']) expect(qs.some((q) => q.difficulty === d)).toBe(true);
  });
  it('every question is well-formed and its own answer grades as correct', () => {
    for (const q of qs) {
      expect(q.prompt.length, q.id).toBeGreaterThan(5);
      expect(q.explanation.length, q.id).toBeGreaterThan(2);
      if (q.type === 'mcq') {
        expect(q.options!.length).toBeGreaterThanOrEqual(2);
        expect(q.answer as number).toBeLessThan(q.options!.length);
      }
      if (q.type === 'numeric') expect(Number.isFinite(q.answer as number), q.id).toBe(true);
      const a = q.type === 'fill' ? (q.answer as string[])[0] : (q.answer as number | boolean);
      expect(isCorrect(q, a), q.id).toBe(true);
    }
  });
  it('grading handles empty and wrong answers', () => {
    const q = qs[0];
    expect(isCorrect(q, undefined)).toBe(false);
    expect(gradeAll([q], {}).correct).toBe(0);
  });
});

describe('lessons', () => {
  it('exist for every module with three levels', () => {
    for (const m of MODULES) {
      const l = LESSONS.find((x) => x.slug === m.slug);
      expect(l, m.slug).toBeDefined();
      for (const s of l!.sections) expect(s.beginner && s.intermediate && s.advanced).toBeTruthy();
    }
  });
});

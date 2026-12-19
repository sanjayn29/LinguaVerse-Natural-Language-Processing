import type { Question } from '../types';
import { HANDWRITTEN } from './handwritten';
import { generateQuestions } from './generated';

let cache: Question[] | null = null;

export function allQuestions(): Question[] {
  if (!cache) cache = [...HANDWRITTEN, ...generateQuestions()];
  return cache;
}

export function questionsFor(module: string): Question[] {
  return allQuestions().filter((q) => q.module === module);
}

/** Deterministic seeded selection so a quiz can be reproduced. */
export function pickQuestions(pool: Question[], count: number, seed: number): Question[] {
  const arr = pool.slice();
  let s = seed >>> 0 || 1;
  for (let i = arr.length - 1; i > 0; i--) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    const j = s % (i + 1);
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr.slice(0, count);
}

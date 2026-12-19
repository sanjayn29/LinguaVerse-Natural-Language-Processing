import type { Lesson } from '../types';
import { LESSONS_1 } from './part1';
import { LESSONS_2 } from './part2';
import { LESSONS_3 } from './part3';

export const LESSONS: Lesson[] = [...LESSONS_1, ...LESSONS_2, ...LESSONS_3];

export function lessonFor(slug: string): Lesson | undefined {
  return LESSONS.find((l) => l.slug === slug);
}

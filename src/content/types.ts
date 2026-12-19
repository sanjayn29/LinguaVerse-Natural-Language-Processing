export interface LessonSection {
  title: string;
  beginner: string;
  intermediate: string;
  advanced: string;
}

export interface Lesson {
  slug: string;
  intro: string;
  sections: LessonSection[];
  terminology: Array<[string, string]>;
  applications: string[];
  advantages: string[];
  limitations: string[];
  misconceptions: Array<{ myth: string; fact: string }>;
  formulas?: Array<{ label: string; tex: string; note?: string }>;
  intuition: string;
}

export type Difficulty = 'beginner' | 'intermediate' | 'advanced';
export type QuestionType = 'mcq' | 'tf' | 'numeric' | 'fill';

export interface Question {
  id: string;
  module: string;
  difficulty: Difficulty;
  type: QuestionType;
  category: 'concept' | 'numerical' | 'predict-output' | 'scenario' | 'architecture' | 'tokenization' | 'calculation' | 'pipeline';
  prompt: string;
  options?: string[];
  /** mcq: option index · tf: boolean · numeric: number · fill: accepted answers (lowercase) */
  answer: number | boolean | string[];
  tolerance?: number;
  explanation: string;
}

export interface Analogy {
  concept: string;
  analogy: string;
  where: string; // where the analogy breaks down
  module: string;
  emoji: string;
}

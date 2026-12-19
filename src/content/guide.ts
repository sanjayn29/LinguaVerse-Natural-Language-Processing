import type { TraceStep } from '../types/trace';
import type { Level } from '../stores/settings';
import { lessonFor } from './lessons';
import { questionsFor } from './questions';
import { ANALOGIES } from './analogies';
import { navBySlug } from './modules';
import { displayAnswer } from '../components/assessments/grade';

export type GuideAction =
  | 'concept' | 'simple' | 'step' | 'formula' | 'token-removed' | 'similar' | 'predict-class' | 'attention-score' | 'retrieved' | 'example' | 'mistakes' | 'practice';

export const GUIDE_ACTIONS: Array<{ id: GuideAction; label: string; needsFact?: string }> = [
  { id: 'concept', label: 'Explain this concept' },
  { id: 'simple', label: 'Explain in simple English' },
  { id: 'step', label: 'Explain the current step' },
  { id: 'formula', label: 'Explain this formula' },
  { id: 'token-removed', label: 'Why was this token removed?', needsFact: 'removedTokens' },
  { id: 'similar', label: 'Why are these words similar?', needsFact: 'similarity' },
  { id: 'predict-class', label: 'Why did the model predict this class?', needsFact: 'prediction' },
  { id: 'attention-score', label: 'Explain this attention score', needsFact: 'attention' },
  { id: 'retrieved', label: 'Why was this document retrieved?', needsFact: 'retrieval' },
  { id: 'example', label: 'Give a real-world example' },
  { id: 'mistakes', label: 'Show common mistakes' },
  { id: 'practice', label: 'Give a practice question' },
];

export interface GuideContext {
  module: string | null;
  step: TraceStep | null;
  facts: Record<string, string>;
  level: Level;
  seed: number;
}

/**
 * Deterministic teaching assistant. Every answer is assembled from curated lesson content or from the
 * CURRENT simulation state (trace step / facts published by experiments). No external AI is called.
 * Architecture note: an optional AI provider could implement the same `answer(action, ctx)` signature
 * behind a server-side proxy (never exposing keys in the browser).
 */
export function guideAnswer(action: GuideAction, ctx: GuideContext): string {
  const lesson = ctx.module ? lessonFor(ctx.module) : undefined;
  const title = ctx.module ? navBySlug(ctx.module)?.title : undefined;
  if (!lesson && !['practice', 'step'].includes(action)) return 'Open one of the 18 learning modules and I will explain its concepts, the current animation step and your experiment results.';
  switch (action) {
    case 'concept':
      return `${title}: ${lesson!.intro}\n\n${lesson!.sections.map((s) => `• ${s.title} — ${s[ctx.level]}`).join('\n\n')}`;
    case 'simple':
      return `In simple words: ${lesson!.intuition}\n\n${lesson!.sections[0].beginner}`;
    case 'step': {
      const s = ctx.step;
      if (!s) return 'Play a Concept Theater animation (Watch or Code & Math stage) and ask again — I will explain whichever step is on screen.';
      return [`Step ${s.step + 1}: ${s.title}`, s.explanation, s.operation ? `Calculation: ${s.operation}` : '', s.decision ? `Decision: ${s.decision}` : ''].filter(Boolean).join('\n\n');
    }
    case 'formula': {
      const f = lesson!.formulas;
      if (!f?.length) return `This module focuses on concepts rather than a single formula. Key idea: ${lesson!.intuition}`;
      return f.map((x) => `${x.label}: ${x.tex.replace(/\\[a-z]+\{?|[{}]/g, ' ').replace(/\s+/g, ' ').trim()}${x.note ? ` — ${x.note}` : ''}`).join('\n\n') + '\n\nSee the Code & Math stage for the formula rendered with live substituted values.';
    }
    case 'token-removed':
      return ctx.facts.removedTokens
        ? `In your last run these tokens were removed: ${ctx.facts.removedTokens}. They are on the stop-word list — very frequent function words that usually carry little topical information. For sentiment or question answering, words like "not" or "who" matter, so enable "keep negations" or disable stop-word removal.`
        : 'Run the Text Transformation Pipeline with Stop Word Removal enabled, then ask again.';
    case 'similar':
      return ctx.facts.similarity
        ? `${ctx.facts.similarity}\n\nVectors are compared by cosine similarity: words used in similar contexts during training receive vectors pointing in similar directions. With a small training corpus, similarity reflects co-occurrence in that corpus only.`
        : 'Select two words in the Embedding Space (or compare two documents in the Cosine Similarity Simulator), then ask again.';
    case 'predict-class':
      return ctx.facts.prediction ? `${ctx.facts.prediction}\n\nThe model chose the class with the highest score. Scores come from patterns in the training split only; they are not guarantees, and small datasets give unreliable decisions.` : 'Train a model in the Text Classification or Sentiment experiment and classify a sentence, then ask again.';
    case 'attention-score':
      return ctx.facts.attention ? `${ctx.facts.attention}\n\nThe weight is softmax over (q·k)/√d_k across the row, so it depends on how well this query matches every key, not just one.` : 'Click a cell of the attention heatmap in the Attention module, then ask again.';
    case 'retrieved':
      return ctx.facts.retrieval ? `${ctx.facts.retrieval}\n\nRetrieval ranks chunks by score only; a high score means lexical or vector similarity, not guaranteed relevance or truth.` : 'Run a query in the Semantic Search & RAG laboratory, then ask again.';
    case 'example':
      return `Real-world applications of ${title}:\n${lesson!.applications.map((a) => `• ${a}`).join('\n')}${(() => {
        const an = ANALOGIES.find((a) => a.module === ctx.module);
        return an ? `\n\nAnalogy: ${an.concept} is like ${an.analogy.charAt(0).toLowerCase()}${an.analogy.slice(1)}\nWhere it breaks down: ${an.where}` : '';
      })()}`;
    case 'mistakes':
      return lesson!.misconceptions.map((m) => `✗ ${m.myth}\n✓ ${m.fact}`).join('\n\n');
    case 'practice': {
      const qs = ctx.module ? questionsFor(ctx.module) : [];
      if (!qs.length) return 'Open a module to get a practice question.';
      const q = qs[ctx.seed % qs.length];
      return `${q.prompt}${q.options ? '\n' + q.options.map((o, i) => `  ${String.fromCharCode(65 + i)}. ${o}`).join('\n') : ''}\n\n(Answer: ${displayAnswer(q)} — ${q.explanation})`;
    }
  }
}

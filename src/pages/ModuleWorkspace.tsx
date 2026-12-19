import { useState } from 'react';
import { Card, Callout } from '../components/common/ui';

const details: Record<string, { title: string; summary: string; steps: string[] }> = {
  Attention: { title: 'Attention Mechanism', summary: 'Inspect how query, key, and value vectors combine to produce a weighted context representation.', steps: ['Build Q, K, and V projections', 'Scale query-key dot products', 'Normalize scores with softmax', 'Combine value vectors'] },
  Transformers: { title: 'Transformer Architecture', summary: 'Trace information through positional encoding, self-attention, feed-forward layers, and residual connections.', steps: ['Token embeddings', 'Positional information', 'Multi-head self-attention', 'Feed-forward block'] },
  BertAndGpt: { title: 'BERT and GPT', summary: 'Compare bidirectional masked-language modeling with left-to-right autoregressive generation.', steps: ['Context direction', 'Training objective', 'Input representation', 'Typical use cases'] },
  NLPApplications: { title: 'NLP Applications', summary: 'Explore how language processing supports search, translation, summarization, and conversational interfaces.', steps: ['Task definition', 'Input and output', 'Model choice', 'Evaluation'] },
  LargeLanguageModels: { title: 'Large Language Models', summary: 'Explore token prediction, context windows, sampling, and the limits of browser-based inference.', steps: ['Tokenize the prompt', 'Predict next-token scores', 'Apply a sampling strategy', 'Append the selected token'] },
  SemanticSearchAndRAG: { title: 'Semantic Search and RAG', summary: 'Follow document chunking and retrieval, then inspect how retrieved evidence can ground a response.', steps: ['Split source documents', 'Represent chunks', 'Rank by similarity', 'Inspect supporting evidence'] },
  Evaluation: { title: 'Evaluation and Responsible AI', summary: 'Choose metrics that match the task and inspect how data quality, bias, and leakage affect evaluation.', steps: ['Define the task', 'Select a metric', 'Inspect error cases', 'Check data and limitations'] },
  Playground: { title: 'LinguaVerse Playground', summary: 'A unified workspace for trying NLP transformations on your own text.', steps: ['Enter text', 'Choose a transformation', 'Inspect intermediate output', 'Compare results'] },
  Assessment: { title: 'Assessment Center', summary: 'Practice core NLP ideas with worked examples and check your reasoning step by step.', steps: ['Select a topic', 'Solve the prompt', 'Review the calculation', 'Revisit missed concepts'] },
  Progress: { title: 'Learning Progress', summary: 'Track lessons completed and revisit areas where you want more practice.', steps: ['Review completed modules', 'Inspect recent experiments', 'Choose a review topic', 'Continue learning'] },
};

export function ModuleWorkspace({ module }: { module: keyof typeof details }) {
  const info = details[module];
  const [active, setActive] = useState(0);
  return <section className="w-full min-w-0">
    <header className="mb-5"><p className="font-mono text-xs uppercase tracking-widest text-violet">Interactive learning studio</p><h1 className="mt-2 font-display text-3xl font-bold">{info.title}</h1><p className="mt-2 max-w-3xl text-sm text-muted">{info.summary}</p></header>
    <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_280px]">
      <Card title="Concept walkthrough" subtitle="Select a stage to inspect the learning sequence.">
        <div className="flex flex-wrap gap-2">{info.steps.map((step, i) => <button key={step} onClick={() => setActive(i)} className={`rounded-lg border px-3 py-2 text-left text-sm transition ${active === i ? 'border-violet bg-violet/10 text-fg' : 'border-line bg-card2 text-muted hover:text-fg'}`}>{String(i + 1).padStart(2, '0')} · {step}</button>)}</div>
        <div className="mt-4 rounded-xl border border-line bg-card2 p-4"><div className="font-mono text-xs text-violet">STAGE {String(active + 1).padStart(2, '0')} / {String(info.steps.length).padStart(2, '0')}</div><h2 className="mt-2 font-display text-lg font-semibold">{info.steps[active]}</h2><p className="mt-2 text-sm leading-6 text-muted">This module section is being built. The walkthrough structure is interactive; calculations and model outputs will be added when the corresponding engine is available.</p></div>
      </Card>
      <Card title="Module status"><Callout title="Learning workspace" kind="info">This route is connected and navigable. It does not claim to run an NLP model or generate measured results yet.</Callout></Card>
    </div>
  </section>;
}

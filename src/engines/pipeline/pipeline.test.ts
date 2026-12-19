import { describe, expect, it } from 'vitest';
import { canConnect, runPipeline, topologicalSort, wouldCreateCycle, type PNode } from './index';

const nodes: PNode[] = [
  { id: 'a', type: 'textInput', config: { text: 'The cats are running in Chennai. I love it!' } },
  { id: 'b', type: 'lowercase' },
  { id: 'c', type: 'tokenize' },
  { id: 'd', type: 'stopwords' },
  { id: 'e', type: 'stem' },
  { id: 'f', type: 'output' },
];
const edges = [
  { source: 'a', target: 'b' }, { source: 'b', target: 'c' }, { source: 'c', target: 'd' }, { source: 'd', target: 'e' }, { source: 'e', target: 'f' },
];

describe('pipeline', () => {
  it('sorts topologically', () => {
    expect(topologicalSort(nodes, edges).order).toEqual(['a', 'b', 'c', 'd', 'e', 'f']);
  });
  it('detects cycles', () => {
    expect(wouldCreateCycle(nodes, edges, { source: 'e', target: 'b' })).toBe(true);
    expect(wouldCreateCycle(nodes, edges, { source: 'a', target: 'f' })).toBe(false);
    const r = runPipeline(nodes, [...edges, { source: 'e', target: 'b' }]);
    expect(r.cycle).not.toBeNull();
  });
  it('validates connection types', () => {
    expect(canConnect('textInput', 'tokenize').ok).toBe(true);
    expect(canConnect('textInput', 'stopwords').ok).toBe(false);
    expect(canConnect('output', 'tokenize').ok).toBe(false);
    expect(canConnect('tokenize', 'textInput').ok).toBe(false);
  });
  it('executes and passes data', () => {
    const r = runPipeline(nodes, edges);
    expect(r.results.f.value?.kind).toBe('tokens');
    expect(r.results.f.value?.value).toEqual(['cat', 'run', 'chennai', '.', 'love', '!']);
  });
  it('propagates errors downstream', () => {
    const r = runPipeline([{ id: 'a', type: 'textInput', config: { text: '' } }, { id: 'b', type: 'tokenize' }], [{ source: 'a', target: 'b' }]);
    expect(r.results.a.error).toMatch(/empty/);
    expect(r.results.b.error).toMatch(/Upstream/);
  });
  it('runs models', () => {
    const r = runPipeline([
      { id: 'a', type: 'textInput', config: { text: 'Win a free prize now, call to claim cash' } },
      { id: 'b', type: 'classify', config: { dataset: 'spam' } },
      { id: 'c', type: 'sentiment' },
      { id: 'd', type: 'ner' },
      { id: 'e', type: 'embeddings' },
    ], [{ source: 'a', target: 'b' }, { source: 'a', target: 'c' }, { source: 'a', target: 'd' }, { source: 'a', target: 'e' }]);
    expect(r.results.b.value?.value).toEqual(['spam']);
    expect(r.results.e.value?.kind).toBe('vectors');
  });
});

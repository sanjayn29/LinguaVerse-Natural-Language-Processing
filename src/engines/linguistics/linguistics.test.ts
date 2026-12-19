import { describe, expect, it } from 'vitest';
import { CURATED_PARSES, npChunks, posTag, validateParse } from './index';
import { aspectSentiment, lexiconSentiment } from './sentiment';
import { bioTags, entityMetrics, locateEntities, ruleBasedNER } from './ner';
import { NER_EXAMPLES } from '../../datasets';

describe('POS tagger', () => {
  it('tags a simple sentence', () => {
    const tags = posTag('The student reads a book.').map((t) => t.tag);
    expect(tags).toEqual(['DET', 'NOUN', 'VERB', 'DET', 'NOUN', 'PUNCT']);
  });
  it('uses suffix and context rules', () => {
    const r = posTag('She wants to classify documents carefully.');
    expect(r.find((t) => t.token === 'classify')?.tag).toBe('VERB');
    expect(r.find((t) => t.token === 'carefully')?.tag).toBe('ADV');
  });
  it('NP chunker', () => {
    expect(npChunks(posTag('The quick brown fox jumps over the lazy dog')).map((c) => c.text)).toEqual(['The quick brown fox', 'the lazy dog']);
  });
});

describe('curated parses', () => {
  it.each(CURATED_PARSES.map((p) => [p.id, p] as const))('%s is a valid tree', (_, p) => {
    expect(validateParse(p.tokens)).toEqual([]);
  });
  it('detects cycles', () => {
    expect(validateParse([{ id: 1, form: 'a', upos: 'X', head: 2, deprel: 'x' }, { id: 2, form: 'b', upos: 'X', head: 1, deprel: 'x' }]).length).toBeGreaterThan(0);
  });
});

describe('sentiment', () => {
  it('positive, negative, neutral', () => {
    expect(lexiconSentiment('I love this excellent phone').label).toBe('positive');
    expect(lexiconSentiment('This is a terrible waste of money').label).toBe('negative');
    expect(lexiconSentiment('The package arrived on Tuesday').label).toBe('neutral');
  });
  it('handles negation', () => {
    expect(lexiconSentiment('This movie is not good').label).toBe('negative');
    expect(lexiconSentiment("I don't hate it").compound).toBeGreaterThan(0);
  });
  it('compound is bounded', () => {
    const s = lexiconSentiment('amazing amazing amazing amazing amazing amazing');
    expect(s.compound).toBeLessThan(1);
  });
  it('aspect based', () => {
    const r = aspectSentiment('The camera is excellent, but the battery life is terrible.');
    expect(r.find((a) => a.aspect === 'camera')?.label).toBe('positive');
    expect(r.find((a) => a.aspect === 'battery life')?.label).toBe('negative');
    expect(r.find((a) => a.aspect === 'battery')).toBeUndefined();
  });
});

describe('NER', () => {
  it.each(NER_EXAMPLES.map((e) => [e.text, e] as const))('recognizes gold entities in "%s"', (_, ex) => {
    const gold = locateEntities(ex.text, ex.entities);
    const pred = ruleBasedNER(ex.text);
    const m = entityMetrics(gold, pred);
    expect(m.recall).toBeGreaterThanOrEqual(0.75);
  });
  it('BIO tags multi-token entities', () => {
    const text = 'Priya Sharma joined Tata Motors.';
    const tags = bioTags(text, ruleBasedNER(text)).map((t) => `${t.token}/${t.tag}`);
    expect(tags).toEqual(['Priya/B-PERSON', 'Sharma/I-PERSON', 'joined/O', 'Tata/B-ORG', 'Motors/I-ORG', './O']);
  });
  it('entity metrics', () => {
    const m = entityMetrics([{ start: 0, end: 5, type: 'PERSON' }, { start: 10, end: 15, type: 'LOC' }], [{ start: 0, end: 5, type: 'PERSON' }, { start: 10, end: 15, type: 'ORG' }]);
    expect(m.precision).toBe(0.5);
    expect(m.recall).toBe(0.5);
    expect(entityMetrics([], []).f1).toBe(0);
  });
  it('handles empty text', () => expect(ruleBasedNER('')).toEqual([]));
});

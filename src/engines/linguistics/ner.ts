import type { EntityType } from '../../datasets';

export interface Entity {
  text: string;
  type: EntityType;
  start: number;
  end: number;
  rule: string;
  score?: number; // only for model predictions
}

const MONTHS = 'January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec';
const DAYS = 'Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|today|tomorrow|yesterday';

export const ORG_GAZETTEER = ['Google', 'Microsoft', 'Apple', 'Amazon', 'Infosys', 'Wipro', 'TCS', 'Tata Motors', 'Reliance', 'OpenAI', 'Anthropic', 'Meta', 'IBM', 'NASA', 'ISRO', 'United Nations', 'World Bank', 'Flipkart', 'Zoho', 'HDFC Bank', 'Samsung', 'Netflix'];
export const LOC_GAZETTEER = ['India', 'Chennai', 'Bangalore', 'Bengaluru', 'Mumbai', 'Delhi', 'New Delhi', 'Hyderabad', 'Kolkata', 'Coimbatore', 'Madurai', 'Tamil Nadu', 'Kerala', 'Paris', 'London', 'New York', 'Tokyo', 'France', 'Japan', 'Germany', 'China', 'USA', 'United States', 'Europe', 'Asia', 'California', 'Singapore', 'Rome', 'Italy'];
export const PERSON_FIRST_NAMES = ['Priya', 'Arjun', 'Ravi', 'Anita', 'Rahul', 'Kavya', 'Sanjana', 'Vikram', 'Meera', 'Karthik', 'Divya', 'John', 'Mary', 'Alice', 'Bob', 'Maria', 'David', 'Sarah', 'Ahmed', 'Wei', 'Lakshmi', 'Suresh'];
const ORG_SUFFIX = 'Inc|Ltd|Limited|Corp|Corporation|University|Institute|College|Bank|Motors|Technologies|Labs|Foundation|Group|School|Hospital';

const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

const RULES: Array<{ type: EntityType; re: RegExp; rule: string; group?: number }> = [
  { type: 'MONEY', re: /(?:[$₹€£]|Rs\.?\s?|USD\s?|INR\s?)\d[\d,]*(?:\.\d+)?(?:\s(?:million|billion|thousand|crore|lakh))?|\b\d[\d,]*(?:\.\d+)?\s(?:dollars|rupees|euros)\b/g, rule: 'currency pattern' },
  { type: 'PERCENT', re: /\b\d+(?:\.\d+)?\s?(?:%|percent\b)/g, rule: 'percentage pattern' },
  { type: 'TIME', re: /\b\d{1,2}:\d{2}(?:\s?(?:am|pm|AM|PM))?|\b\d{1,2}\s?(?:am|pm|AM|PM)\b/g, rule: 'clock-time pattern' },
  { type: 'DATE', re: new RegExp(`\\b\\d{1,2}\\s(?:${MONTHS})(?:,?\\s\\d{4})?\\b|\\b(?:${MONTHS})\\s\\d{1,2}(?:,\\s?\\d{4})?\\b|\\b(?:${MONTHS})\\s\\d{4}\\b|\\b\\d{4}-\\d{2}-\\d{2}\\b|\\b(?:${DAYS})\\b`, 'g'), rule: 'date pattern' },
  { type: 'PERSON', re: /\b(?:Mr|Mrs|Ms|Dr|Prof)\.?\s((?:\p{Lu}\p{Ll}+)(?:\s\p{Lu}\p{Ll}+)*)/gu, rule: 'title + capitalized name', group: 1 },
  { type: 'ORG', re: new RegExp(`\\b(?:\\p{Lu}[\\p{L}&]+\\s)+(?:${ORG_SUFFIX})\\b`, 'gu'), rule: 'capitalized words + organization suffix' },
  { type: 'ORG', re: new RegExp(`\\b(?:${ORG_GAZETTEER.map(esc).join('|')})\\b`, 'g'), rule: 'organization gazetteer' },
  { type: 'LOC', re: new RegExp(`\\b(?:${LOC_GAZETTEER.map(esc).join('|')})\\b`, 'g'), rule: 'location gazetteer' },
  { type: 'PERSON', re: new RegExp(`\\b(?:${PERSON_FIRST_NAMES.join('|')})(?:\\s\\p{Lu}\\p{Ll}+)?\\b`, 'gu'), rule: 'first-name list (+ capitalized surname)' },
];

/** Rule-based NER (regular expressions + gazetteers). Earlier rules win on overlap; longer spans win among equals. */
export function ruleBasedNER(text: string): Entity[] {
  const cands: Entity[] = [];
  RULES.forEach((r, priority) => {
    for (const m of text.matchAll(r.re)) {
      const span = r.group ? m[r.group] : m[0];
      const start = m.index! + (r.group ? m[0].indexOf(span) : 0);
      cands.push({ text: span, type: r.type, start, end: start + span.length, rule: r.rule, score: priority });
    }
  });
  cands.sort((a, b) => (a.score! - b.score!) || (b.end - b.start) - (a.end - a.start));
  const chosen: Entity[] = [];
  for (const c of cands) if (!chosen.some((e) => c.start < e.end && e.start < c.end)) chosen.push(c);
  return chosen.map(({ score: _s, ...e }) => e).sort((a, b) => a.start - b.start);
}

export interface BIOToken {
  token: string;
  start: number;
  end: number;
  tag: string; // B-TYPE, I-TYPE or O
}

export function bioTags(text: string, entities: Array<Pick<Entity, 'start' | 'end' | 'type'>>): BIOToken[] {
  const out: BIOToken[] = [];
  for (const m of text.matchAll(/[\p{L}\p{M}\p{N}$₹€£%:.,']+|[^\s]/gu)) {
    let tok = m[0];
    let start = m.index!;
    // split trailing sentence punctuation from words (keep 4.5, 10:30, $2)
    const trail = tok.match(/[.,]+$/);
    const pieces: Array<[string, number]> = [];
    if (trail && tok.length > trail[0].length) {
      pieces.push([tok.slice(0, -trail[0].length), start]);
      pieces.push([trail[0], start + tok.length - trail[0].length]);
    } else pieces.push([tok, start]);
    for ([tok, start] of pieces) {
      const end = start + tok.length;
      const e = entities.find((x) => start >= x.start && end <= x.end);
      if (!e) out.push({ token: tok, start, end, tag: 'O' });
      else {
        const prev = out.at(-1);
        const inside = prev && prev.tag !== 'O' && prev.tag.slice(2) === e.type && prev.end > e.start;
        out.push({ token: tok, start, end, tag: `${inside ? 'I' : 'B'}-${e.type}` });
      }
    }
  }
  return out;
}

export function entityMetrics(gold: Array<Pick<Entity, 'start' | 'end' | 'type'>>, pred: Array<Pick<Entity, 'start' | 'end' | 'type'>>) {
  const key = (e: Pick<Entity, 'start' | 'end' | 'type'>) => `${e.start}:${e.end}:${e.type}`;
  const g = new Set(gold.map(key));
  const p = new Set(pred.map(key));
  const tp = [...p].filter((k) => g.has(k)).length;
  const precision = p.size ? tp / p.size : 0;
  const recall = g.size ? tp / g.size : 0;
  return { tp, fp: p.size - tp, fn: g.size - tp, precision, recall, f1: precision + recall ? (2 * precision * recall) / (precision + recall) : 0 };
}

/** Converts gold annotations given as surface strings into character spans (first occurrence after previous entity). */
export function locateEntities(text: string, ents: Array<{ text: string; type: EntityType }>) {
  let from = 0;
  return ents.map((e) => {
    const start = text.indexOf(e.text, from);
    if (start < 0) throw new Error(`Entity "${e.text}" not found in text`);
    from = start + e.text.length;
    return { ...e, start, end: start + e.text.length };
  });
}

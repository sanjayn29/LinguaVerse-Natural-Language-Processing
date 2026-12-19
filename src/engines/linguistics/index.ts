import { wordTokenize } from '../tokenization';

/** Universal Dependencies POS tags used by the educational tagger. */
export type UPOS = 'NOUN' | 'PROPN' | 'VERB' | 'AUX' | 'ADJ' | 'ADV' | 'PRON' | 'DET' | 'ADP' | 'CCONJ' | 'SCONJ' | 'PART' | 'NUM' | 'INTJ' | 'PUNCT' | 'X';

export const UPOS_INFO: Record<UPOS, { name: string; role: string; color: string }> = {
  NOUN: { name: 'Noun', role: 'Names a person, place, thing or idea', color: '#22d3ee' },
  PROPN: { name: 'Proper noun', role: 'Name of a specific entity', color: '#06b6d4' },
  VERB: { name: 'Verb', role: 'Action or state', color: '#a78bfa' },
  AUX: { name: 'Auxiliary', role: 'Helps a main verb (tense, mood, voice)', color: '#c4b5fd' },
  ADJ: { name: 'Adjective', role: 'Describes a noun', color: '#34d399' },
  ADV: { name: 'Adverb', role: 'Modifies a verb, adjective or adverb', color: '#fbbf24' },
  PRON: { name: 'Pronoun', role: 'Stands in for a noun', color: '#f472b6' },
  DET: { name: 'Determiner', role: 'Introduces a noun (articles, demonstratives)', color: '#94a3b8' },
  ADP: { name: 'Adposition', role: 'Preposition relating words (in, on, with)', color: '#fb923c' },
  CCONJ: { name: 'Coordinating conj.', role: 'Joins equal parts (and, but, or)', color: '#f87171' },
  SCONJ: { name: 'Subordinating conj.', role: 'Introduces a dependent clause (because, if)', color: '#fca5a5' },
  PART: { name: 'Particle', role: 'Function word such as "to" or "not"', color: '#e879f9' },
  NUM: { name: 'Numeral', role: 'Number', color: '#60a5fa' },
  INTJ: { name: 'Interjection', role: 'Exclamation', color: '#facc15' },
  PUNCT: { name: 'Punctuation', role: 'Punctuation mark', color: '#64748b' },
  X: { name: 'Other', role: 'Unknown', color: '#64748b' },
};

const LEX: Record<string, UPOS> = {};
const add = (tag: UPOS, words: string) => words.split(/\s+/).forEach((w) => w && (LEX[w] = tag));
add('DET', 'the a an this that these those every each some any no all both either neither another my your his her its our their');
add('PRON', 'i you he she it we they me him us them myself yourself himself herself itself ourselves themselves who whom what which mine yours hers ours theirs someone something anyone everyone nobody');
add('ADP', 'in on at by with from to of for about over under into onto through across after before between among during without within near behind above below beside around against along');
add('CCONJ', 'and but or nor yet so');
add('SCONJ', 'because although though if unless while whereas since that whether when where until');
add('AUX', 'is am are was were be been being has have had do does did will would shall should can could may might must');
add('PART', "not n't to 's");
add('ADV', 'very quickly slowly really always never often sometimes here there now then today tomorrow yesterday soon also too quite almost just still already again only well extremely');
add('INTJ', 'oh wow hey hello ouch yes alas');
add('ADJ', 'good bad big small large new old young quick lazy brown red happy sad tired great long short high low natural artificial human deep simple complex beautiful terrible excellent important different same first last next many few little own other');
add('VERB', 'saw see sees seeing seen read reads reading wrote write writes writing jumps jump jumped run runs ran running understand understands understood learn learns learned learning love loves loved make makes made go goes went gone take takes took cross crossed crosses say says said think thinks thought know knows knew get gets got give gives gave find finds found tell tells told come comes came walk walks walked study studies studied predict predicts predicted process processes processed explain explains explained eat eats ate chase chases chased sleep sleeps slept starts start started');
add('NOUN', 'man woman child people student students teacher book books telescope bank river street animal dog cat fox language model models machine machines data text word words sentence time day year way world life hand part place case week company system program question work government number night point home water room mother area money story fact month lot right study job eye letter friend intelligence future network attention transformer camera battery phone movie food');

const isCap = (w: string) => /^\p{Lu}/u.test(w);

/**
 * Educational rule-based POS tagger:
 * 1) closed-class lexicon, 2) numbers/punctuation, 3) suffix heuristics, 4) a few contextual (Brill-style) rules.
 * Accuracy is far below statistical/neural taggers; every tag carries the rule that produced it.
 */
export function posTag(sentence: string): Array<{ token: string; tag: UPOS; rule: string }> {
  const toks = wordTokenize(sentence);
  const out = toks.map((tok, i) => {
    const w = tok.toLowerCase();
    if (/^[\p{P}\p{S}]+$/u.test(tok)) return { token: tok, tag: 'PUNCT' as UPOS, rule: 'punctuation character' };
    if (/^\d+([.,]\d+)?$/.test(tok) || /^(one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million)$/.test(w)) return { token: tok, tag: 'NUM' as UPOS, rule: 'number pattern' };
    if (LEX[w]) return { token: tok, tag: LEX[w], rule: 'lexicon lookup' };
    if (isCap(tok) && i > 0) return { token: tok, tag: 'PROPN' as UPOS, rule: 'capitalized word not at sentence start' };
    if (/ly$/.test(w)) return { token: tok, tag: 'ADV' as UPOS, rule: 'suffix -ly' };
    if (/(ous|ful|able|ible|ive|less|ic|al|ish)$/.test(w)) return { token: tok, tag: 'ADJ' as UPOS, rule: 'adjective suffix' };
    if (/(ing|ed|ize|ise|ify|ate)$/.test(w)) return { token: tok, tag: 'VERB' as UPOS, rule: 'verb suffix' };
    if (/(tion|sion|ment|ness|ity|ism|er|or|ist|ance|ence|ship|s)$/.test(w)) return { token: tok, tag: 'NOUN' as UPOS, rule: 'noun suffix / plural' };
    return { token: tok, tag: 'NOUN' as UPOS, rule: 'default (most common open class)' };
  });
  // contextual rules
  for (let i = 0; i < out.length; i++) {
    const prev = out[i - 1];
    const next = out[i + 1];
    if (prev && prev.token.toLowerCase() === 'to' && out[i].tag === 'NOUN' && out[i].rule !== 'lexicon lookup') {
      out[i] = { ...out[i], tag: 'VERB', rule: 'contextual: "to" + word → infinitive verb' };
      prev.tag = 'PART';
      prev.rule = 'contextual: infinitive marker';
    }
    if (prev && (prev.tag === 'DET' || prev.tag === 'ADJ') && out[i].tag === 'VERB' && out[i].rule !== 'lexicon lookup' && !(next && next.tag === 'NOUN')) {
      out[i] = { ...out[i], tag: 'NOUN', rule: 'contextual: determiner/adjective + word → noun' };
    }
    if (prev && prev.tag === 'AUX' && out[i].tag === 'NOUN' && /(ing|ed|en)$/.test(out[i].token)) out[i] = { ...out[i], tag: 'VERB', rule: 'contextual: auxiliary + participle → verb' };
    if (i === 0 && isCap(out[i].token) && out[i].rule.startsWith('default') && next && next.tag === 'PROPN') out[i] = { ...out[i], tag: 'PROPN', rule: 'contextual: part of a name' };
  }
  return out;
}

/* ---------------------- Curated dependency parses ---------------------- */

export interface DepToken {
  id: number; // 1-based
  form: string;
  upos: UPOS;
  head: number; // 0 = root
  deprel: string;
}

export interface CuratedParse {
  id: string;
  sentence: string;
  note?: string;
  tokens: DepToken[];
}

export const DEPREL_INFO: Record<string, string> = {
  root: 'Root — the main predicate of the sentence',
  nsubj: 'Nominal subject — who/what performs the action',
  obj: 'Object — what receives the action',
  det: 'Determiner — article or demonstrative attached to a noun',
  amod: 'Adjectival modifier — adjective describing a noun',
  advmod: 'Adverbial modifier',
  case: 'Case marker — preposition attached to its noun',
  obl: 'Oblique nominal — adverbial phrase attached to a verb (e.g. instrument, location)',
  nmod: 'Nominal modifier — noun phrase modifying another noun',
  'nmod:poss': 'Possessive modifier',
  aux: 'Auxiliary verb',
  punct: 'Punctuation',
  cop: 'Copula (linking "be")',
  mark: 'Marker introducing a subordinate clause',
  advcl: 'Adverbial clause modifier',
  compound: 'Compound',
};

const T = (id: number, form: string, upos: UPOS, head: number, deprel: string): DepToken => ({ id, form, upos, head, deprel });

/** Hand-verified Universal Dependencies (v2) style analyses. These are curated examples, NOT output of a parser. */
export const CURATED_PARSES: CuratedParse[] = [
  { id: 'reads', sentence: 'The student reads a book.', tokens: [T(1, 'The', 'DET', 2, 'det'), T(2, 'student', 'NOUN', 3, 'nsubj'), T(3, 'reads', 'VERB', 0, 'root'), T(4, 'a', 'DET', 5, 'det'), T(5, 'book', 'NOUN', 3, 'obj'), T(6, '.', 'PUNCT', 3, 'punct')] },
  {
    id: 'fox', sentence: 'The quick brown fox jumps over the lazy dog.',
    tokens: [T(1, 'The', 'DET', 4, 'det'), T(2, 'quick', 'ADJ', 4, 'amod'), T(3, 'brown', 'ADJ', 4, 'amod'), T(4, 'fox', 'NOUN', 5, 'nsubj'), T(5, 'jumps', 'VERB', 0, 'root'), T(6, 'over', 'ADP', 9, 'case'), T(7, 'the', 'DET', 9, 'det'), T(8, 'lazy', 'ADJ', 9, 'amod'), T(9, 'dog', 'NOUN', 5, 'obl'), T(10, '.', 'PUNCT', 5, 'punct')],
  },
  {
    id: 'telescope-instrument', sentence: 'I saw a man with a telescope.', note: 'Reading 1: I used the telescope to see the man ("with a telescope" attaches to the verb).',
    tokens: [T(1, 'I', 'PRON', 2, 'nsubj'), T(2, 'saw', 'VERB', 0, 'root'), T(3, 'a', 'DET', 4, 'det'), T(4, 'man', 'NOUN', 2, 'obj'), T(5, 'with', 'ADP', 7, 'case'), T(6, 'a', 'DET', 7, 'det'), T(7, 'telescope', 'NOUN', 2, 'obl'), T(8, '.', 'PUNCT', 2, 'punct')],
  },
  {
    id: 'telescope-possession', sentence: 'I saw a man with a telescope.', note: 'Reading 2: the man had the telescope ("with a telescope" attaches to the noun "man").',
    tokens: [T(1, 'I', 'PRON', 2, 'nsubj'), T(2, 'saw', 'VERB', 0, 'root'), T(3, 'a', 'DET', 4, 'det'), T(4, 'man', 'NOUN', 2, 'obj'), T(5, 'with', 'ADP', 7, 'case'), T(6, 'a', 'DET', 7, 'det'), T(7, 'telescope', 'NOUN', 4, 'nmod'), T(8, '.', 'PUNCT', 2, 'punct')],
  },
  {
    id: 'letter', sentence: 'She quickly wrote a long letter to her friend.',
    tokens: [T(1, 'She', 'PRON', 3, 'nsubj'), T(2, 'quickly', 'ADV', 3, 'advmod'), T(3, 'wrote', 'VERB', 0, 'root'), T(4, 'a', 'DET', 6, 'det'), T(5, 'long', 'ADJ', 6, 'amod'), T(6, 'letter', 'NOUN', 3, 'obj'), T(7, 'to', 'ADP', 9, 'case'), T(8, 'her', 'PRON', 9, 'nmod:poss'), T(9, 'friend', 'NOUN', 3, 'obl'), T(10, '.', 'PUNCT', 3, 'punct')],
  },
  {
    id: 'machines', sentence: 'Machines can understand human language.',
    tokens: [T(1, 'Machines', 'NOUN', 3, 'nsubj'), T(2, 'can', 'AUX', 3, 'aux'), T(3, 'understand', 'VERB', 0, 'root'), T(4, 'human', 'ADJ', 5, 'amod'), T(5, 'language', 'NOUN', 3, 'obj'), T(6, '.', 'PUNCT', 3, 'punct')],
  },
];

/** Validates that a parse is a tree: exactly one root, heads in range, no cycles. */
export function validateParse(tokens: DepToken[]): string[] {
  const errors: string[] = [];
  const roots = tokens.filter((t) => t.head === 0);
  if (roots.length !== 1) errors.push(`Expected exactly one root, found ${roots.length}`);
  for (const t of tokens) {
    if (t.head < 0 || t.head > tokens.length) errors.push(`Token ${t.id} has invalid head ${t.head}`);
    const seen = new Set<number>();
    let cur: DepToken | undefined = t;
    while (cur && cur.head !== 0) {
      if (seen.has(cur.id)) {
        errors.push(`Cycle detected at token ${t.id}`);
        break;
      }
      seen.add(cur.id);
      cur = tokens[cur.head - 1];
    }
  }
  return errors;
}

/* --------------------------- Chunking (NP) --------------------------- */

/** Regex-style noun-phrase chunker over POS tags: (DET)? (ADJ)* (NOUN|PROPN)+ */
export function npChunks(tagged: Array<{ token: string; tag: UPOS }>): Array<{ start: number; end: number; text: string }> {
  const chunks: Array<{ start: number; end: number; text: string }> = [];
  let i = 0;
  while (i < tagged.length) {
    let j = i;
    if (tagged[j]?.tag === 'DET' || tagged[j]?.tag === 'PRON' && /^(my|your|his|her|its|our|their)$/i.test(tagged[j].token)) j++;
    while (tagged[j]?.tag === 'ADJ' || tagged[j]?.tag === 'NUM') j++;
    const nounStart = j;
    while (tagged[j]?.tag === 'NOUN' || tagged[j]?.tag === 'PROPN') j++;
    if (j > nounStart) {
      chunks.push({ start: i, end: j, text: tagged.slice(i, j).map((t) => t.token).join(' ') });
      i = j;
    } else i++;
  }
  return chunks;
}

/* ---------------------------- Ambiguity ---------------------------- */

export interface AmbiguityExample {
  sentence: string;
  type: 'Syntactic (attachment)' | 'Lexical (word sense)' | 'Referential (pronoun)' | 'Scope';
  ambiguousSpan: string;
  readings: Array<{ label: string; meaning: string; cue: string }>;
}

export const AMBIGUITY_EXAMPLES: AmbiguityExample[] = [
  { sentence: 'I saw a man with a telescope.', type: 'Syntactic (attachment)', ambiguousSpan: 'with a telescope', readings: [{ label: 'Instrument', meaning: 'I used a telescope to see the man.', cue: 'PP attaches to the verb "saw"' }, { label: 'Possession', meaning: 'I saw a man who was holding a telescope.', cue: 'PP attaches to the noun "man"' }] },
  { sentence: 'The bank is near the river.', type: 'Lexical (word sense)', ambiguousSpan: 'bank', readings: [{ label: 'Financial institution', meaning: 'A bank building is located near the river.', cue: 'Default sense in most corpora' }, { label: 'River bank', meaning: 'The sloping land beside the water is nearby.', cue: '"river" in context raises this sense, but "near the river" makes the financial reading natural too' }] },
  { sentence: 'The animal didn\'t cross the street because it was tired.', type: 'Referential (pronoun)', ambiguousSpan: 'it', readings: [{ label: 'it = animal', meaning: 'The animal was tired.', cue: 'World knowledge: animals get tired, streets do not' }, { label: 'it = street', meaning: '(Implausible) The street was tired.', cue: 'Grammatically possible, semantically odd. Change "tired" to "wide" and the preferred referent flips.' }] },
  { sentence: 'Visiting relatives can be boring.', type: 'Syntactic (attachment)', ambiguousSpan: 'Visiting relatives', readings: [{ label: 'Gerund', meaning: 'The act of visiting relatives can be boring.', cue: '"Visiting" is a verb taking "relatives" as object' }, { label: 'Adjective', meaning: 'Relatives who are visiting can be boring.', cue: '"Visiting" modifies "relatives"' }] },
  { sentence: 'Every student read a book.', type: 'Scope', ambiguousSpan: 'Every … a', readings: [{ label: 'Many books', meaning: 'Each student read some (possibly different) book.', cue: '"every" takes wide scope' }, { label: 'One book', meaning: 'There is one particular book that every student read.', cue: '"a book" takes wide scope' }] },
];

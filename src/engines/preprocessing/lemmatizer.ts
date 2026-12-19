/**
 * Educational dictionary-based lemmatizer.
 * 1. Looks up an irregular-form dictionary (verbs, nouns, adjectives).
 * 2. Applies inflectional suffix rules and accepts a candidate only if it
 *    appears in the base-form lexicon (dictionary validation).
 * 3. Otherwise returns the word unchanged.
 * Unlike WordNet-based lemmatizers it uses a compact lexicon, so coverage is limited
 * and part-of-speech is not disambiguated by context.
 */
export const IRREGULAR: Record<string, string> = {
  am: 'be', is: 'be', are: 'be', was: 'be', were: 'be', been: 'be', being: 'be',
  has: 'have', had: 'have', having: 'have', does: 'do', did: 'do', done: 'do', doing: 'do',
  went: 'go', gone: 'go', goes: 'go', saw: 'see', seen: 'see', took: 'take', taken: 'take',
  made: 'make', came: 'come', got: 'get', gotten: 'get', gave: 'give', given: 'give',
  knew: 'know', known: 'know', thought: 'think', told: 'tell', found: 'find', said: 'say',
  ran: 'run', wrote: 'write', written: 'write', ate: 'eat', eaten: 'eat', began: 'begin', begun: 'begin',
  spoke: 'speak', spoken: 'speak', brought: 'bring', bought: 'buy', taught: 'teach', caught: 'catch',
  felt: 'feel', kept: 'keep', left: 'leave', meant: 'mean', met: 'meet', paid: 'pay', sold: 'sell',
  sent: 'send', stood: 'stand', understood: 'understand', won: 'win', drove: 'drive', driven: 'drive',
  flew: 'fly', flown: 'fly', grew: 'grow', grown: 'grow', drew: 'draw', drawn: 'draw', chose: 'choose', chosen: 'choose',
  children: 'child', men: 'man', women: 'woman', mice: 'mouse', feet: 'foot', teeth: 'tooth', geese: 'goose',
  people: 'person', criteria: 'criterion', phenomena: 'phenomenon', analyses: 'analysis',
  better: 'good', best: 'good', worse: 'bad', worst: 'bad',
};

/** Base forms recognized by the dictionary validator. */
export const LEXICON = new Set(
  `be have do go see take make come get give know think tell find say run write eat begin speak bring buy teach catch feel keep leave mean meet pay sell send stand understand win drive fly grow draw choose
  study student process language natural learn train test token word sentence text machine compute computer analyze analysis classify class predict prediction translate embed embedding vector
  play work walk talk use build create read love like hate need want try cry carry apply reply happy easy busy city country story party baby copy
  child man woman mouse foot tooth goose person criterion phenomenon
  good bad large small big fast slow great nice
  swim stop plan drop shop sit hit cut put
  cat dog box bus church wish fox dish watch glass kiss boss quiz match bench leaf knife wife life wolf half
  change move hope live smile dance decide arrive believe receive
  connect form inform transform represent require produce introduce reduce
  bank river telescope animal street tire future intelligence start
  camera battery phone review product movie film actor plot service food price staff
  network neural layer attention transformer encoder decoder output input weight bias matrix
  document query search retrieve rank chunk index database answer question context
  university company organization location date time money percent capital`.split(/\s+/).filter(Boolean),
);

export interface LemmaResult {
  lemma: string;
  method: 'irregular' | 'rule' | 'unchanged';
  rule?: string;
}

const RULES: Array<{ suffix: string; repl: string[]; name: string }> = [
  { suffix: 'ies', repl: ['y'], name: '-ies → -y' },
  { suffix: 'ves', repl: ['f', 'fe'], name: '-ves → -f(e)' },
  { suffix: 'sses', repl: ['ss'], name: '-sses → -ss' },
  { suffix: 'xes', repl: ['x'], name: '-xes → -x' },
  { suffix: 'ches', repl: ['ch'], name: '-ches → -ch' },
  { suffix: 'shes', repl: ['sh'], name: '-shes → -sh' },
  { suffix: 'zes', repl: ['z', 'ze'], name: '-zes → -z(e)' },
  { suffix: 'ses', repl: ['s', 'se'], name: '-ses → -s(e)' },
  { suffix: 'es', repl: ['e', ''], name: '-es → -e / ∅' },
  { suffix: 's', repl: [''], name: '-s → ∅' },
  { suffix: 'ied', repl: ['y'], name: '-ied → -y' },
  { suffix: 'ed', repl: ['', 'e', '#'], name: '-ed → ∅ / -e' },
  { suffix: 'ying', repl: ['ie', 'y'], name: '-ying → -ie / -y' },
  { suffix: 'ing', repl: ['', 'e', '#'], name: '-ing → ∅ / -e' },
  { suffix: 'iest', repl: ['y'], name: '-iest → -y' },
  { suffix: 'ier', repl: ['y'], name: '-ier → -y' },
  { suffix: 'est', repl: ['', 'e', '#'], name: '-est → ∅' },
  { suffix: 'er', repl: ['', 'e', '#'], name: '-er → ∅' },
];

export function lemmatize(word: string): LemmaResult {
  const w = word.toLowerCase();
  if (IRREGULAR[w]) return { lemma: IRREGULAR[w], method: 'irregular', rule: 'irregular-form dictionary' };
  if (LEXICON.has(w)) return { lemma: w, method: 'unchanged' };
  for (const r of RULES) {
    if (!w.endsWith(r.suffix) || w.length <= r.suffix.length + 1) continue;
    const stem = w.slice(0, -r.suffix.length);
    for (const repl of r.repl) {
      let cand: string;
      if (repl === '#') {
        // undo consonant doubling: running → runn → run
        if (stem.length >= 3 && stem[stem.length - 1] === stem[stem.length - 2]) cand = stem.slice(0, -1);
        else continue;
      } else cand = stem + repl;
      if (LEXICON.has(cand)) return { lemma: cand, method: 'rule', rule: r.name };
    }
  }
  return { lemma: w, method: 'unchanged' };
}

/**
 * Porter stemming algorithm (M.F. Porter, 1980, "An algorithm for suffix stripping").
 * Implementation of the original five steps.
 */
function isConsonant(w: string, i: number): boolean {
  const c = w[i];
  if ('aeiou'.includes(c)) return false;
  if (c === 'y') return i === 0 ? true : !isConsonant(w, i - 1);
  return true;
}

/** m() — the number of VC sequences in the stem. */
export function measure(stem: string): number {
  let n = 0;
  let i = 0;
  const len = stem.length;
  while (i < len && isConsonant(stem, i)) i++;
  while (i < len) {
    while (i < len && !isConsonant(stem, i)) i++;
    if (i >= len) break;
    while (i < len && isConsonant(stem, i)) i++;
    n++;
  }
  return n;
}

function hasVowel(stem: string): boolean {
  for (let i = 0; i < stem.length; i++) if (!isConsonant(stem, i)) return true;
  return false;
}

function endsDoubleConsonant(w: string): boolean {
  const l = w.length;
  return l >= 2 && w[l - 1] === w[l - 2] && isConsonant(w, l - 1);
}

/** *o — stem ends cvc, where the final c is not w, x or y. */
function endsCVC(w: string): boolean {
  const l = w.length;
  if (l < 3) return false;
  return isConsonant(w, l - 3) && !isConsonant(w, l - 2) && isConsonant(w, l - 1) && !'wxy'.includes(w[l - 1]);
}

const step2List: [string, string][] = [
  ['ational', 'ate'], ['tional', 'tion'], ['enci', 'ence'], ['anci', 'ance'], ['izer', 'ize'], ['abli', 'able'],
  ['alli', 'al'], ['entli', 'ent'], ['eli', 'e'], ['ousli', 'ous'], ['ization', 'ize'], ['ation', 'ate'],
  ['ator', 'ate'], ['alism', 'al'], ['iveness', 'ive'], ['fulness', 'ful'], ['ousness', 'ous'], ['aliti', 'al'],
  ['iviti', 'ive'], ['biliti', 'ble'],
];
const step3List: [string, string][] = [
  ['icate', 'ic'], ['ative', ''], ['alize', 'al'], ['iciti', 'ic'], ['ical', 'ic'], ['ful', ''], ['ness', ''],
];
const step4List = ['al', 'ance', 'ence', 'er', 'ic', 'able', 'ible', 'ant', 'ement', 'ment', 'ent', 'ion', 'ou', 'ism', 'ate', 'iti', 'ous', 'ive', 'ize'];

export interface StemTrace {
  rule: string;
  before: string;
  after: string;
}

/** Applies the first matching suffix rule (longest-list order) whose stem satisfies m>0. */
function applyList(w: string, list: [string, string][]): string {
  for (const [s, r] of list) {
    if (!w.endsWith(s)) continue;
    const stem = w.slice(0, w.length - s.length);
    return measure(stem) > 0 ? stem + r : w;
  }
  return w;
}

export function porterStem(word: string, trace?: StemTrace[]): string {
  let w = word.toLowerCase();
  if (w.length <= 2 || !/^[a-z]+$/.test(w)) return w;
  const log = (rule: string, before: string, after: string) => {
    if (trace && before !== after) trace.push({ rule, before, after });
  };

  // Step 1a
  let before = w;
  if (w.endsWith('sses')) w = w.slice(0, -2);
  else if (w.endsWith('ies')) w = w.slice(0, -2);
  else if (w.endsWith('ss')) {
    /* keep */
  } else if (w.endsWith('s')) w = w.slice(0, -1);
  log('1a: plurals (sses→ss, ies→i, s→∅)', before, w);

  // Step 1b
  before = w;
  let extra = false;
  if (w.endsWith('eed')) {
    if (measure(w.slice(0, -3)) > 0) w = w.slice(0, -1);
  } else if (w.endsWith('ed') && hasVowel(w.slice(0, -2))) {
    w = w.slice(0, -2);
    extra = true;
  } else if (w.endsWith('ing') && hasVowel(w.slice(0, -3))) {
    w = w.slice(0, -3);
    extra = true;
  }
  if (extra) {
    if (w.endsWith('at') || w.endsWith('bl') || w.endsWith('iz')) w += 'e';
    else if (endsDoubleConsonant(w) && !/[lsz]$/.test(w)) w = w.slice(0, -1);
    else if (measure(w) === 1 && endsCVC(w)) w += 'e';
  }
  log('1b: -eed / -ed / -ing', before, w);

  // Step 1c
  before = w;
  if (w.endsWith('y') && hasVowel(w.slice(0, -1))) w = w.slice(0, -1) + 'i';
  log('1c: y→i', before, w);

  // Step 2
  before = w;
  w = applyList(w, step2List);
  log('2: double suffixes (m>0)', before, w);

  // Step 3
  before = w;
  w = applyList(w, step3List);
  log('3: -icate, -ful, -ness … (m>0)', before, w);

  // Step 4
  before = w;
  for (const s of step4List) {
    if (!w.endsWith(s)) continue;
    const stem = w.slice(0, -s.length);
    if (s === 'ion') {
      if (measure(stem) > 1 && /[st]$/.test(stem)) w = stem;
    } else if (measure(stem) > 1) w = stem;
    break;
  }
  log('4: remove suffix (m>1)', before, w);

  // Step 5a
  before = w;
  if (w.endsWith('e')) {
    const stem = w.slice(0, -1);
    const m = measure(stem);
    if (m > 1 || (m === 1 && !endsCVC(stem))) w = stem;
  }
  // Step 5b
  if (measure(w) > 1 && endsDoubleConsonant(w) && w.endsWith('l')) w = w.slice(0, -1);
  log('5: tidy final e / ll', before, w);
  return w;
}

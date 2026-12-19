export const CONTRACTIONS: Record<string, string> = {
  "can't": 'cannot', "won't": 'will not', "shan't": 'shall not', "i'm": 'i am', "let's": 'let us',
  "it's": 'it is', "that's": 'that is', "what's": 'what is', "there's": 'there is', "here's": 'here is',
  "he's": 'he is', "she's": 'she is', "who's": 'who is', "where's": 'where is',
};

/** Expand English contractions while preserving the case of the first letter. Possessives are left alone. */
export function expandContractions(text: string): string {
  return text.replace(/\b([A-Za-z]+)['’]([A-Za-z]+)\b/g, (m) => {
    const lower = m.toLowerCase().replace('’', "'");
    let out: string | undefined = CONTRACTIONS[lower];
    if (!out) {
      if (lower.endsWith("n't")) out = lower.slice(0, -3) + ' not';
      else if (lower.endsWith("'re")) out = lower.slice(0, -3) + ' are';
      else if (lower.endsWith("'ve")) out = lower.slice(0, -3) + ' have';
      else if (lower.endsWith("'ll")) out = lower.slice(0, -3) + ' will';
      else if (lower.endsWith("'m")) out = lower.slice(0, -2) + ' am';
      else return m; // possessive ('s) or 'd (would/had ambiguity) — leave unchanged
    }
    return m[0] === m[0].toUpperCase() && m[0] !== m[0].toLowerCase() ? out[0].toUpperCase() + out.slice(1) : out;
  });
}

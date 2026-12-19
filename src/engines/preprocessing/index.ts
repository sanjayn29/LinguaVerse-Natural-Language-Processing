import { makeTracer, type Trace } from '../../types/trace';
import { expandContractions } from './contractions';
import { lemmatize } from './lemmatizer';
import { porterStem } from './porter';
import { STOP_WORDS } from './stopwords';

export { porterStem, measure } from './porter';
export { lemmatize, IRREGULAR, LEXICON } from './lemmatizer';
export { STOP_WORDS, isStopWord } from './stopwords';
export { expandContractions } from './contractions';

export type PreprocessOp =
  | 'unicode'
  | 'html'
  | 'url'
  | 'contractions'
  | 'emoji'
  | 'lowercase'
  | 'numbers'
  | 'punctuation'
  | 'whitespace'
  | 'tokenize'
  | 'stopwords'
  | 'stem'
  | 'lemmatize';

export const OP_INFO: Record<PreprocessOp, { label: string; description: string; operatesOn: 'text' | 'tokens' }> = {
  unicode: { label: 'Unicode Normalization (NFKC)', description: 'Maps compatibility characters (e.g. "ﬁ", full-width letters) to canonical forms so identical-looking text compares equal.', operatesOn: 'text' },
  html: { label: 'HTML Tag Removal', description: 'Strips markup such as <b> or <div> and decodes common entities.', operatesOn: 'text' },
  url: { label: 'URL & Email Removal', description: 'Replaces links and email addresses with placeholder tokens.', operatesOn: 'text' },
  contractions: { label: 'Expand Contractions', description: '"don\'t" → "do not". Helps negation handling.', operatesOn: 'text' },
  emoji: { label: 'Emoji Handling', description: 'Replaces emoji with descriptive tags such as <emoji:smile> (keeps sentiment signal).', operatesOn: 'text' },
  lowercase: { label: 'Lowercasing', description: 'Case-folds text so "Language" and "language" become one feature.', operatesOn: 'text' },
  numbers: { label: 'Number Handling', description: 'Replaces digit sequences with a <num> placeholder.', operatesOn: 'text' },
  punctuation: { label: 'Punctuation Removal', description: 'Removes Unicode punctuation and symbol characters (keeps in-word apostrophes and placeholders).', operatesOn: 'text' },
  whitespace: { label: 'Whitespace Normalization', description: 'Collapses runs of spaces, tabs and newlines.', operatesOn: 'text' },
  tokenize: { label: 'Tokenization', description: 'Splits text into word tokens.', operatesOn: 'text' },
  stopwords: { label: 'Stop Word Removal', description: 'Removes very frequent function words.', operatesOn: 'tokens' },
  stem: { label: 'Stemming (Porter)', description: 'Chops suffixes with rules — may produce non-words.', operatesOn: 'tokens' },
  lemmatize: { label: 'Lemmatization (dictionary)', description: 'Maps words to dictionary base forms.', operatesOn: 'tokens' },
};

export const OP_ORDER: PreprocessOp[] = ['unicode', 'html', 'url', 'contractions', 'emoji', 'lowercase', 'numbers', 'punctuation', 'whitespace', 'tokenize', 'stopwords', 'stem', 'lemmatize'];

const EMOJI_NAMES: Record<string, string> = {
  '😀': 'grin', '😃': 'smile', '😄': 'smile', '😊': 'smile', '🙂': 'smile', '😂': 'laugh', '🤣': 'laugh', '😍': 'love', '❤': 'heart',
  '👍': 'thumbs_up', '👎': 'thumbs_down', '😢': 'sad', '😭': 'cry', '😡': 'angry', '😠': 'angry', '🔥': 'fire', '🎉': 'celebrate', '🤔': 'thinking', '😐': 'neutral',
};

export function removeHtml(t: string): string {
  return t
    .replace(/<script[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style[\s\S]*?<\/style>/gi, ' ')
    .replace(/<\/?[a-z][^>]*>/gi, ' ')
    .replace(/&nbsp;/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'");
}
export function removeUrls(t: string): string {
  return t.replace(/\b(?:https?:\/\/|www\.)\S+/gi, ' <url> ').replace(/\b[\w.+-]+@[\w-]+\.[\w.-]+\b/g, ' <email> ');
}
export function handleEmoji(t: string): string {
  return t.replace(/\p{Extended_Pictographic}\uFE0F?/gu, (m) => ` <emoji:${EMOJI_NAMES[m.replace('\uFE0F', '')] ?? 'symbol'}> `);
}
export function replaceNumbers(t: string): string {
  return t.replace(/\b\d+(?:[.,]\d+)*\b/g, '<num>');
}
/** Removes punctuation but keeps placeholder tags like <url> intact and keeps in-word apostrophes. */
export function removePunctuation(t: string): string {
  const placeholders: string[] = [];
  const masked = t.replace(/<[a-z_:]+>/gi, (m) => {
    placeholders.push(m);
    return `\u0000${placeholders.length - 1}\u0000`;
  });
  const stripped = masked
    .replace(/(?<=\p{L})['’](?=\p{L})/gu, '\u0001')
    .replace(/[\p{P}\p{S}]/gu, ' ')
    .replace(/\u0001/g, "'");
  return stripped.replace(/\u0000(\d+)\u0000/g, (_, i) => placeholders[Number(i)]);
}
export function normalizeWhitespace(t: string): string {
  return t.replace(/\s+/g, ' ').trim();
}
/** Unicode-aware word tokenizer: letters/marks/digits (incl. Tamil, Devanagari, …), placeholder tags, or single symbols. */
export function simpleTokenize(t: string): string[] {
  return t.match(/<[a-z_:]+>|[\p{L}\p{M}\p{N}]+(?:['’][\p{L}\p{M}]+)*|[^\s\p{L}\p{M}\p{N}]/gu) ?? [];
}

export type TokenStatus = 'preserved' | 'modified' | 'removed';

export interface PreprocessState {
  text: string;
  tokens: string[] | null;
  /** status of tokens relative to previous step (for highlighting) */
  diff?: Array<{ token: string; status: TokenStatus; from?: string }>;
}

export interface PreprocessOptions {
  ops: PreprocessOp[];
  customStopWords?: string[];
  keepNegations?: boolean;
}

const NEGATIONS = new Set(['not', 'no', 'nor', 'never', 'cannot']);

export function runPreprocessing(input: string, opts: PreprocessOptions): { trace: Trace<PreprocessState>; final: PreprocessState } {
  const t = makeTracer<PreprocessState>();
  const enabled = new Set(opts.ops);
  const stop = new Set([...STOP_WORDS, ...(opts.customStopWords ?? []).map((s) => s.toLowerCase())]);
  let state: PreprocessState = { text: input, tokens: null };
  t.push({ title: 'Raw Text', current: state, explanation: 'The original input before any transformation.', codeLine: 1, activeComponents: ['raw'], variables: { characters: [...input].length } });

  const needTokens = enabled.has('tokenize') || enabled.has('stopwords') || enabled.has('stem') || enabled.has('lemmatize');
  let line = 1;
  for (const op of OP_ORDER) {
    line++;
    if (!enabled.has(op) && !(op === 'tokenize' && needTokens)) continue;
    const prev = state;
    let next: PreprocessState = state;
    let explanation = OP_INFO[op].description;
    let decision: string | undefined;
    if (OP_INFO[op].operatesOn === 'text' && op !== 'tokenize') {
      if (state.tokens) continue;
      let text = state.text;
      switch (op) {
        case 'unicode': text = text.normalize('NFKC'); break;
        case 'html': text = removeHtml(text); break;
        case 'url': text = removeUrls(text); break;
        case 'contractions': text = expandContractions(text); break;
        case 'emoji': text = handleEmoji(text); break;
        case 'lowercase': text = text.toLocaleLowerCase(); break;
        case 'numbers': text = replaceNumbers(text); break;
        case 'punctuation': text = removePunctuation(text); break;
        case 'whitespace': text = normalizeWhitespace(text); break;
      }
      next = { text, tokens: null };
      decision = text === prev.text ? 'No change — nothing in the text matched this operation.' : 'Text modified.';
    } else if (op === 'tokenize') {
      const toks = simpleTokenize(state.text);
      next = { text: state.text, tokens: toks, diff: toks.map((tk) => ({ token: tk, status: 'preserved' as const })) };
      explanation = `Split into ${toks.length} tokens using a Unicode-aware regular expression (letters, marks and digits form words; every other symbol is its own token).`;
    } else if (state.tokens) {
      const diff: NonNullable<PreprocessState['diff']> = [];
      const out: string[] = [];
      for (const tk of state.tokens) {
        if (op === 'stopwords') {
          const low = tk.toLowerCase();
          if (stop.has(low) && !(opts.keepNegations && NEGATIONS.has(low))) diff.push({ token: tk, status: 'removed' });
          else {
            diff.push({ token: tk, status: 'preserved' });
            out.push(tk);
          }
        } else {
          const nw = op === 'stem' ? (/^[a-z]+$/i.test(tk) ? porterStem(tk) : tk) : /^[a-z]+$/i.test(tk) ? lemmatize(tk).lemma : tk;
          const isModified = nw !== tk.toLowerCase();
          diff.push({ token: nw, status: isModified ? 'modified' : 'preserved', from: isModified ? tk : undefined });
          out.push(nw);
        }
      }
      next = { text: out.join(' '), tokens: out, diff };
      const removed = diff.filter((d) => d.status === 'removed').length;
      const modified = diff.filter((d) => d.status === 'modified').length;
      decision = op === 'stopwords' ? `${removed} token(s) removed.` : `${modified} token(s) changed.`;
    }
    state = next;
    t.push({
      title: OP_INFO[op].label,
      previous: prev,
      current: next,
      explanation,
      decision,
      codeLine: line,
      activeComponents: [op],
      operation: op,
      variables: { tokens: next.tokens?.length ?? '—', characters: [...next.text].length },
    });
  }
  t.push({ title: 'Output', current: state, explanation: 'Final preprocessed representation, ready for feature extraction.', output: state.tokens ?? state.text, codeLine: line + 1, activeComponents: ['output'] });
  return { trace: t.steps, final: state };
}

/** Convenience used by other engines: lowercase + punctuation removal + tokenize (+ optional stop word removal). */
export function basicTokens(text: string, removeStop = false): string[] {
  const toks = simpleTokenize(removePunctuation(text.toLocaleLowerCase()));
  return removeStop ? toks.filter((t) => !STOP_WORDS.has(t)) : toks;
}

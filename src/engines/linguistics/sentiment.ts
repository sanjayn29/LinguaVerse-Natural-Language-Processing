import { wordTokenize } from '../tokenization';

/**
 * LinguaVerse sentiment lexicon: an ORIGINAL, small hand-built word list with polarity scores in [−3, 3].
 * The scoring rules (negation, intensifiers, "but", normalization x/√(x²+α)) are inspired by VADER
 * (Hutto & Gilbert, 2014), but the lexicon and constants are our own simplified versions.
 */
export const SENTIMENT_LEXICON: Record<string, number> = {
  love: 3, loved: 3, amazing: 3, excellent: 3, fantastic: 3, brilliant: 3, superb: 3, outstanding: 3, wonderful: 3, perfect: 3, best: 3,
  great: 2.5, awesome: 2.8, delicious: 2.5, beautiful: 2.5, happy: 2.2, enjoy: 2, enjoyed: 2, recommend: 2, recommended: 2, impressive: 2.2,
  good: 1.9, nice: 1.8, friendly: 1.8, helpful: 1.8, smooth: 1.4, fast: 1.2, quick: 1.1, comfortable: 1.6, clean: 1.3, easy: 1.4, fine: 0.8, like: 1.3, liked: 1.3, works: 0.8, useful: 1.6, spotless: 2,
  bad: -2.2, poor: -2, slow: -1.3, boring: -1.8, disappointing: -2.2, disappointed: -2.2, buggy: -1.8, dirty: -1.9, rude: -2.2, cold: -0.8, broken: -2, problem: -1.4, issue: -1.1, expensive: -1.2, overheats: -1.8, drains: -1.2, tasteless: -1.8, noisy: -1.4,
  terrible: -3, awful: -3, horrible: -3, worst: -3, hate: -3, hated: -3, useless: -2.5, waste: -2.3, angry: -2.3, sad: -2, annoying: -2, pathetic: -2.8,
};

const NEGATORS = new Set(['not', 'no', 'never', "n't", 'none', 'nobody', 'nothing', 'neither', 'nor', 'cannot', 'without', "don't", "doesn't", "didn't", "isn't", "wasn't", "aren't", "won't", "can't"]);
const BOOSTERS: Record<string, number> = { very: 0.3, really: 0.3, extremely: 0.5, absolutely: 0.5, so: 0.25, incredibly: 0.5, totally: 0.3, quite: 0.15, slightly: -0.3, somewhat: -0.25, barely: -0.4, kind: -0.2 };
const NEGATION_SCALAR = -0.75;
const ALPHA = 15;

export interface TokenContribution {
  token: string;
  base: number;
  final: number;
  modifiers: string[];
}

export interface LexiconSentiment {
  label: 'positive' | 'negative' | 'neutral';
  compound: number; // normalized score in (−1, 1) — NOT a probability
  raw: number;
  contributions: TokenContribution[];
}

export function lexiconSentiment(text: string): LexiconSentiment {
  const toks = wordTokenize(text);
  const lower = toks.map((t) => t.toLowerCase());
  const butIdx = lower.findIndex((w) => w === 'but' || w === 'however');
  const contributions: TokenContribution[] = [];
  let raw = 0;
  lower.forEach((w, i) => {
    const base = SENTIMENT_LEXICON[w];
    if (base === undefined) return;
    let s = base;
    const mods: string[] = [];
    for (let k = 1; k <= 3 && i - k >= 0; k++) {
      const p = lower[i - k];
      if (BOOSTERS[p] !== undefined && k === 1) {
        s += Math.sign(s) * BOOSTERS[p];
        mods.push(`booster "${p}" ${BOOSTERS[p] > 0 ? '+' : ''}${BOOSTERS[p]}`);
      }
      if (NEGATORS.has(p) || p.endsWith("n't")) {
        s *= NEGATION_SCALAR;
        mods.push(`negated by "${p}" (×${NEGATION_SCALAR})`);
        break;
      }
    }
    if (butIdx >= 0) {
      if (i < butIdx) {
        s *= 0.5;
        mods.push('before "but" (×0.5)');
      } else if (i > butIdx) {
        s *= 1.5;
        mods.push('after "but" (×1.5)');
      }
    }
    if (/!/.test(text) && s !== 0) {
      const ex = Math.min(3, (text.match(/!/g) ?? []).length);
      s += Math.sign(s) * 0.292 * ex * (1 / Math.max(1, contributions.length + 1));
    }
    contributions.push({ token: toks[i], base, final: s, modifiers: mods });
    raw += s;
  });
  const compound = raw / Math.sqrt(raw * raw + ALPHA);
  return { label: compound >= 0.05 ? 'positive' : compound <= -0.05 ? 'negative' : 'neutral', compound, raw, contributions };
}

/* ----------------------- Aspect-based sentiment ----------------------- */

export const ASPECT_TERMS = ['camera', 'battery', 'battery life', 'screen', 'display', 'price', 'performance', 'design', 'sound', 'food', 'service', 'staff', 'ambience', 'room', 'location', 'plot', 'acting', 'music', 'delivery', 'quality', 'app', 'keyboard', 'speed'];

export interface AspectResult {
  aspect: string;
  clause: string;
  label: LexiconSentiment['label'];
  compound: number;
  evidence: string[];
}

/** Rule-based ABSA: split into clauses at contrastive/coordinating words, then pair each known aspect term with its clause's lexicon sentiment. */
export function aspectSentiment(text: string, aspects = ASPECT_TERMS): AspectResult[] {
  const clauses = text.split(/\b(?:but|however|although|though|whereas|while|and)\b|[,;.]/i).map((c) => c.trim()).filter(Boolean);
  const out: AspectResult[] = [];
  const sorted = [...aspects].sort((a, b) => b.length - a.length);
  for (const clause of clauses) {
    const low = clause.toLowerCase();
    const found = new Set<string>();
    for (const a of sorted) if (new RegExp(`\\b${a}\\b`).test(low) && ![...found].some((f) => f.includes(a))) found.add(a);
    if (!found.size) continue;
    const s = lexiconSentiment(clause);
    for (const a of found) out.push({ aspect: a, clause, label: s.label, compound: s.compound, evidence: s.contributions.map((c) => c.token) });
  }
  return out;
}

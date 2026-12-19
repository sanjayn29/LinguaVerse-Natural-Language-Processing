import { useLab } from '../../stores/lab';

/**
 * Optional pretrained models via Transformers.js (ONNX Runtime Web). Nothing is downloaded until the
 * student explicitly clicks "Load model". Files are fetched from the Hugging Face Hub and cached by the
 * browser (Cache Storage), so subsequent loads work offline in the same browser.
 * Sizes are APPROXIMATE download sizes of the quantized weights; the progress bar shows actual bytes.
 */
export interface ModelSpec {
  id: string;
  task: string;
  model: string;
  label: string;
  approxMB: number;
  note: string;
}

export const MODELS: Record<string, ModelSpec> = {
  sentiment: { id: 'sentiment', task: 'sentiment-analysis', model: 'Xenova/distilbert-base-uncased-finetuned-sst-2-english', label: 'DistilBERT SST-2 (sentiment)', approxMB: 67, note: 'Binary positive/negative English sentiment.' },
  ner: { id: 'ner', task: 'token-classification', model: 'Xenova/bert-base-NER', label: 'BERT-base NER (CoNLL-2003)', approxMB: 110, note: 'PER, ORG, LOC, MISC only — no DATE/MONEY.' },
  fillMask: { id: 'fillMask', task: 'fill-mask', model: 'Xenova/distilbert-base-uncased', label: 'DistilBERT (masked LM)', approxMB: 67, note: 'Use [MASK] in your sentence.' },
  embed: { id: 'embed', task: 'feature-extraction', model: 'Xenova/all-MiniLM-L6-v2', label: 'all-MiniLM-L6-v2 (sentence embeddings, 384-d)', approxMB: 23, note: 'English sentence embeddings for semantic search.' },
  qa: { id: 'qa', task: 'question-answering', model: 'Xenova/distilbert-base-cased-distilled-squad', label: 'DistilBERT SQuAD (extractive QA)', approxMB: 65, note: 'Predicts an answer span inside the context.' },
  summarize: { id: 'summarize', task: 'summarization', model: 'Xenova/distilbart-cnn-6-6', label: 'DistilBART CNN (abstractive summaries)', approxMB: 290, note: 'Large download; slow on low-end devices.' },
  translate: { id: 'translate', task: 'translation', model: 'Xenova/opus-mt-en-de', label: 'Opus-MT English→German', approxMB: 75, note: 'English to German only.' },
  generate: { id: 'generate', task: 'text-generation', model: 'Xenova/distilgpt2', label: 'DistilGPT-2 (text generation)', approxMB: 85, note: 'Small 2019-era model: outputs are often incoherent.' },
};

type AnyPipeline = (input: unknown, opts?: Record<string, unknown>) => Promise<unknown>;
const cache = new Map<string, Promise<AnyPipeline>>();

export function browserSupport(): { ok: boolean; reason?: string } {
  if (typeof window === 'undefined') return { ok: false, reason: 'Not running in a browser.' };
  if (typeof WebAssembly === 'undefined') return { ok: false, reason: 'WebAssembly is not supported in this browser.' };
  return { ok: true };
}

export async function loadModel(id: keyof typeof MODELS): Promise<AnyPipeline> {
  const spec = MODELS[id];
  const support = browserSupport();
  if (!support.ok) throw new Error(support.reason);
  if (cache.has(id)) return cache.get(id)!;
  const lab = useLab.getState();
  lab.setModel(id, { status: 'loading', progress: 0, loadedBytes: 0, error: undefined });
  const files = new Map<string, { loaded: number; total: number }>();
  const p = (async () => {
    const tf = await import('@huggingface/transformers');
    const pipe = await tf.pipeline(spec.task as Parameters<typeof tf.pipeline>[0], spec.model, {
      dtype: 'q8',
      progress_callback: (e: { status?: string; file?: string; loaded?: number; total?: number }) => {
        if (e.file && typeof e.loaded === 'number' && typeof e.total === 'number') {
          files.set(e.file, { loaded: e.loaded, total: e.total });
          const loaded = [...files.values()].reduce((a, f) => a + f.loaded, 0);
          const total = [...files.values()].reduce((a, f) => a + f.total, 0);
          useLab.getState().setModel(id, { progress: total ? loaded / total : 0, loadedBytes: loaded });
        }
      },
    } as Record<string, unknown>);
    useLab.getState().setModel(id, { status: 'ready', progress: 1 });
    return pipe as unknown as AnyPipeline;
  })();
  cache.set(id, p);
  try {
    return await p;
  } catch (e) {
    cache.delete(id);
    useLab.getState().setModel(id, { status: 'error', error: (e as Error).message || 'Download failed (are you offline?)' });
    throw e;
  }
}

export async function runModel<T = unknown>(id: keyof typeof MODELS, input: unknown, opts?: Record<string, unknown>): Promise<T> {
  const pipe = await loadModel(id);
  return (await pipe(input, opts)) as T;
}

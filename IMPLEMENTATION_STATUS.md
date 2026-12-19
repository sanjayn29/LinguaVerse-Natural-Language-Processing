# Implementation Status

Updated 2026-12-19

## Completed in this foundation

- Vite + React + TypeScript application shell, responsive dark/light theme, collapsible desktop navigation, module navigation, and search filtering.
- Overview dashboard with course roadmap, locally derived module completion count, and a selectable pipeline theater.
- Browser-local progress persistence.
- Unicode-aware tokenization (word and punctuation units) with NFC normalization.
- Preprocessing lab with lowercase, punctuation, and stop-word controls.
- Smoothed TF–IDF calculation across a small visible example corpus.
- Bigram maximum-likelihood next-token candidates from the entered corpus.
- Small lexicon sentiment baseline, explicitly labeled as a non-trained model.
- Reduced motion CSS preference and responsive layouts.

## Pending roadmap

- Full lesson content and six-stage lesson plans for all 18 curriculum modules.
- BPE training theater, stemming and dictionary lemmatization UI, POS/dependency parsers.
- Dense vector training/visualization, Naive Bayes training and evaluation, entity recognition, sequence/attention/Transformer computations.
- Real multi-stage trace controller, audio narration, fullscreen/presentation mode.
- Local document ingestion, chunking and retrieval comparison, pipeline builder, experiment save/export, and dataset uploads.
- Curated assessment bank, assessment history, streaks, achievements, and richer progress analytics.
- Model adapters and model-source documentation (no model is currently downloaded or run).
- Accessibility audit and cross-browser/end-to-end validation.

## Test and build results

- `npm run build`: passed (Vite production bundle, 1567 modules transformed).
- Full TypeScript type check: not run successfully; `@types/react` / `@types/react-dom` are not present and the environment's npm cache is offline (`ENOTCACHED`).
- Unit/integration/E2E tests: not yet configured for this starter; no coverage claim is made.

## Technical decisions and limitations

- All implemented algorithms run locally in the browser; no API or backend is required.
- TF–IDF uses `tf=count/document-token-count`, `idf=ln((1+N)/(1+df))+1`; values are rounded to three decimal places for display.
- The bigram demo uses unsmoothed maximum-likelihood estimates and tokenizes words only.
- Sentiment uses a small visible-in-code English word list. It cannot model negation, sarcasm, or context and must not be interpreted as a dependable classifier.
- The pipeline theater's later stages are illustrative labels, not computed vector/model inference.
- Google Fonts are requested by CSS when network access is available; system fonts remain the fallback.
- Progress is stored in browser localStorage on the current device.

## Models and datasets

No pretrained models or external datasets are bundled. Dashboard examples are synthetic teaching text.

## Browser compatibility

The tokenizer uses Unicode property escapes and `String.prototype.normalize`; use a modern browser. Older browser validation remains pending.

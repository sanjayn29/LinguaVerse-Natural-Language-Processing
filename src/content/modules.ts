import type { LucideIcon } from 'lucide-react';
import {
  Home, BookOpen, Scissors, Puzzle, GitBranch, Grid3x3, Orbit, Workflow, Tags, Smile, ScanText, Repeat, Eye, Layers, Bot, Rocket, Brain, Search, ShieldCheck, FlaskConical, GraduationCap, Trophy,
} from 'lucide-react';

export interface NavEntry {
  num: string;
  slug: string;
  title: string;
  short: string;
  icon: LucideIcon;
  kind: 'overview' | 'module' | 'tool';
  phase?: string;
}

export const NAV: NavEntry[] = [
  { num: '00', slug: '', title: 'Overview', short: 'Dashboard and learning roadmap', icon: Home, kind: 'overview' },
  { num: '01', slug: 'fundamentals', title: 'NLP Fundamentals', short: 'What NLP is, linguistic levels and ambiguity', icon: BookOpen, kind: 'module', phase: 'Foundations' },
  { num: '02', slug: 'preprocessing', title: 'Text Preprocessing', short: 'Cleaning, stop words, stemming and lemmatization', icon: Scissors, kind: 'module', phase: 'Classical NLP' },
  { num: '03', slug: 'tokenization', title: 'Tokenization and Subword Models', short: 'Words, characters, BPE, WordPiece, Unigram', icon: Puzzle, kind: 'module', phase: 'Classical NLP' },
  { num: '04', slug: 'linguistic-analysis', title: 'Linguistic Analysis', short: 'POS tagging, chunking and dependency parsing', icon: GitBranch, kind: 'module', phase: 'Classical NLP' },
  { num: '05', slug: 'text-representation', title: 'Text Representation', short: 'One-hot, BoW, n-grams, TF-IDF, cosine', icon: Grid3x3, kind: 'module', phase: 'Classical NLP' },
  { num: '06', slug: 'embeddings', title: 'Word Embeddings', short: 'Word2Vec, vector spaces and analogies', icon: Orbit, kind: 'module', phase: 'Classical NLP' },
  { num: '07', slug: 'language-modeling', title: 'Language Modeling', short: 'N-grams, smoothing, perplexity, generation', icon: Workflow, kind: 'module', phase: 'Statistical NLP' },
  { num: '08', slug: 'classification', title: 'Text Classification', short: 'Naive Bayes, LR, SVM, KNN, trees', icon: Tags, kind: 'module', phase: 'Statistical NLP' },
  { num: '09', slug: 'sentiment', title: 'Sentiment Analysis', short: 'Lexicons, classifiers and aspects', icon: Smile, kind: 'module', phase: 'Statistical NLP' },
  { num: '10', slug: 'ner', title: 'Named Entity Recognition', short: 'Entities, BIO tagging and evaluation', icon: ScanText, kind: 'module', phase: 'Statistical NLP' },
  { num: '11', slug: 'sequence-models', title: 'Sequence Models', short: 'RNN, LSTM, GRU and BPTT', icon: Repeat, kind: 'module', phase: 'Deep Learning' },
  { num: '12', slug: 'attention', title: 'Attention Mechanism', short: 'Q, K, V and scaled dot-product attention', icon: Eye, kind: 'module', phase: 'Deep Learning' },
  { num: '13', slug: 'transformers', title: 'Transformer Architecture', short: 'Positional encoding, blocks, masking', icon: Layers, kind: 'module', phase: 'Deep Learning' },
  { num: '14', slug: 'bert-gpt', title: 'BERT and GPT', short: 'Encoders, decoders, MLM and next-token', icon: Bot, kind: 'module', phase: 'Generative AI' },
  { num: '15', slug: 'applications', title: 'NLP Applications', short: 'Summarization, QA, translation, topics', icon: Rocket, kind: 'module', phase: 'Generative AI' },
  { num: '16', slug: 'llms', title: 'Large Language Models', short: 'Decoding, prompting, context, LoRA', icon: Brain, kind: 'module', phase: 'Generative AI' },
  { num: '17', slug: 'rag', title: 'Semantic Search and RAG', short: 'Chunking, vector search, grounded answers', icon: Search, kind: 'module', phase: 'Generative AI' },
  { num: '18', slug: 'evaluation', title: 'NLP Evaluation and Responsible AI', short: 'Metrics, BLEU/ROUGE, bias and safety', icon: ShieldCheck, kind: 'module', phase: 'Generative AI' },
  { num: '19', slug: 'playground', title: 'LinguaVerse Playground', short: 'Pipeline builder and research studio', icon: FlaskConical, kind: 'tool' },
  { num: '20', slug: 'assessment', title: 'Assessment Center', short: '200+ questions with detailed feedback', icon: GraduationCap, kind: 'tool' },
  { num: '21', slug: 'progress', title: 'My Learning Progress', short: 'Statistics, streaks and achievements', icon: Trophy, kind: 'tool' },
];

export const MODULES = NAV.filter((n) => n.kind === 'module');
export const ROADMAP_MODULES = MODULES.filter((module) => Number(module.num) <= 11);

export function navBySlug(slug: string): NavEntry | undefined {
  return NAV.find((n) => n.slug === slug);
}

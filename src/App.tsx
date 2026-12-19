import { lazy } from 'react';
import { createBrowserRouter, RouterProvider, Link } from 'react-router-dom';
import { Layout } from './components/layout/Layout';

const Overview = lazy(() => import('./pages/Overview'));
const Fundamentals = lazy(() => import('./pages/Fundamentals'));
const Preprocessing = lazy(() => import('./pages/Preprocessing'));
const Tokenization = lazy(() => import('./pages/Tokenization'));
const LinguisticAnalysis = lazy(() => import('./pages/LinguisticAnalysis'));
const TextRepresentation = lazy(() => import('./pages/TextRepresentation'));
const Embeddings = lazy(() => import('./pages/Embeddings'));
const LanguageModeling = lazy(() => import('./pages/LanguageModeling'));
const Classification = lazy(() => import('./pages/Classification'));
const SentimentAnalysis = lazy(() => import('./pages/SentimentAnalysis'));
const EntityRecognition = lazy(() => import('./pages/EntityRecognition'));
const SequenceModels = lazy(() => import('./pages/SequenceModels'));
const Attention = lazy(() => import('./pages/Attention'));
const Transformers = lazy(() => import('./pages/Transformers'));
const BertAndGpt = lazy(() => import('./pages/BertAndGpt'));
const NLPApplications = lazy(() => import('./pages/NLPApplications'));
const LargeLanguageModels = lazy(() => import('./pages/LargeLanguageModels'));
const SemanticSearchAndRAG = lazy(() => import('./pages/SemanticSearchAndRAG'));
const Evaluation = lazy(() => import('./pages/Evaluation'));
const Playground = lazy(() => import('./pages/Playground'));
const Assessment = lazy(() => import('./pages/Assessment'));
const Progress = lazy(() => import('./pages/Progress'));

function NotFound() {
  return (
    <div className="card mx-auto mt-10 max-w-md p-8 text-center">
      <h1 className="font-display text-2xl font-bold">Page not found</h1>
      <p className="mt-2 text-sm text-muted">This route does not exist in LinguaVerse.</p>
      <Link to="/" className="mt-4 inline-block text-violet">
        Back to the overview
      </Link>
    </div>
  );
}

const router = createBrowserRouter([
  {
    path: '/',
    element: <Layout />,
    children: [
      { index: true, element: <Overview /> },
      { path: 'fundamentals', element: <Fundamentals /> },
      { path: 'preprocessing', element: <Preprocessing /> },
      { path: 'tokenization', element: <Tokenization /> },
      { path: 'linguistic-analysis', element: <LinguisticAnalysis /> },
      { path: 'text-representation', element: <TextRepresentation /> },
      { path: 'embeddings', element: <Embeddings /> },
      { path: 'language-modeling', element: <LanguageModeling /> },
      { path: 'classification', element: <Classification /> },
      { path: 'sentiment', element: <SentimentAnalysis /> },
      { path: 'ner', element: <EntityRecognition /> },
      { path: 'sequence-models', element: <SequenceModels /> },
      { path: 'attention', element: <Attention /> },
      { path: 'transformers', element: <Transformers /> },
      { path: 'bert-gpt', element: <BertAndGpt /> },
      { path: 'applications', element: <NLPApplications /> },
      { path: 'llms', element: <LargeLanguageModels /> },
      { path: 'rag', element: <SemanticSearchAndRAG /> },
      { path: 'evaluation', element: <Evaluation /> },
      { path: 'playground', element: <Playground /> },
      { path: 'assessment', element: <Assessment /> },
      { path: 'progress', element: <Progress /> },
      { path: '*', element: <NotFound /> },
    ],
  },
]);

export default function App() {
  return <RouterProvider router={router} />;
}

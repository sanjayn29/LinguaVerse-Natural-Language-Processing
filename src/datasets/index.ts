/**
 * Built-in educational datasets. All examples are ORIGINAL SYNTHETIC sentences written for LinguaVerse
 * (no third-party data). They are intentionally small so experiments run instantly in the browser;
 * metrics measured on them have high variance and do not reflect real-world performance.
 */
import type { LabeledDataset } from '../utils/csv';

export interface BuiltinDataset extends LabeledDataset {
  id: string;
  name: string;
  description: string;
}

function ds(id: string, name: string, description: string, rows: Array<[string, string]>): BuiltinDataset {
  return { id, name, description, texts: rows.map((r) => r[0]), labels: rows.map((r) => r[1]) };
}

export const SPAM_DATASET = ds('spam', 'Spam Detection', 'Short SMS-style messages labelled spam or ham (legitimate).', [
  ['Congratulations! You have won a free cruise. Call now to claim your prize', 'spam'],
  ['URGENT: your account will be suspended, verify your password at this link', 'spam'],
  ['Win cash instantly!!! Reply WIN to enter the lucky draw', 'spam'],
  ['Limited offer: buy one get three free, click here before midnight', 'spam'],
  ['You are selected for a guaranteed loan with zero interest, apply now', 'spam'],
  ['Claim your exclusive reward voucher worth 5000 today only', 'spam'],
  ['Free ringtones and wallpapers, text GO to subscribe', 'spam'],
  ['Your lottery number has been chosen, send bank details to receive money', 'spam'],
  ['Hot deal! Cheap watches and phones, free shipping, order now', 'spam'],
  ['Earn money from home, no experience needed, click the link to start', 'spam'],
  ['Final notice: claim your prize before it expires, call this number', 'spam'],
  ['Act now and get a free gift card, limited stock, reply YES', 'spam'],
  ['Exclusive winner alert, cash prize waiting, verify identity now', 'spam'],
  ['Get rich quick with this secret investment, guaranteed returns', 'spam'],
  ['Free entry to win a brand new car, text CAR now', 'spam'],
  ['Hey, are we still meeting for lunch tomorrow?', 'ham'],
  ['Can you send me the notes from today\'s NLP lecture?', 'ham'],
  ['I will reach the station by six, please wait near the gate', 'ham'],
  ['Mom asked if you are coming home this weekend', 'ham'],
  ['The project review has been moved to Thursday afternoon', 'ham'],
  ['Thanks for helping me with the assignment yesterday', 'ham'],
  ['Did you finish reading the chapter on word embeddings?', 'ham'],
  ['Let\'s study together in the library after class', 'ham'],
  ['Happy birthday! Hope you have a wonderful day', 'ham'],
  ['Please bring your laptop for the lab session', 'ham'],
  ['I am running late, start the meeting without me', 'ham'],
  ['The professor shared the slides on the course page', 'ham'],
  ['Shall we order pizza for dinner tonight?', 'ham'],
  ['Call me when you are free, I have a quick question', 'ham'],
  ['Our team presentation went really well today', 'ham'],
]);

export const SENTIMENT_DATASET = ds('sentiment', 'Sentiment Classification', 'Product and movie reviews labelled positive, negative or neutral.', [
  ['I absolutely love this phone, the camera is brilliant', 'positive'],
  ['Fantastic movie with a moving story and great acting', 'positive'],
  ['The food was delicious and the staff were very friendly', 'positive'],
  ['Excellent battery life and a beautiful display', 'positive'],
  ['This course made difficult topics easy to understand', 'positive'],
  ['Great value for money, highly recommended', 'positive'],
  ['The service was quick and the room was spotless', 'positive'],
  ['What a wonderful experience, I will definitely return', 'positive'],
  ['Superb sound quality and very comfortable to wear', 'positive'],
  ['The app is smooth, fast and well designed', 'positive'],
  ['Terrible product, it stopped working after two days', 'negative'],
  ['The movie was boring and far too long', 'negative'],
  ['Awful customer service, nobody answered my complaint', 'negative'],
  ['The battery drains quickly and the phone overheats', 'negative'],
  ['Very disappointing, the quality is poor', 'negative'],
  ['The food was cold and tasteless', 'negative'],
  ['I hate the new update, it is slow and buggy', 'negative'],
  ['Worst purchase ever, a complete waste of money', 'negative'],
  ['The plot made no sense and the acting was bad', 'negative'],
  ['Rude staff and a dirty room, never again', 'negative'],
  ['The package arrived on Tuesday', 'neutral'],
  ['The phone comes in black and silver', 'neutral'],
  ['The movie is two hours long', 'neutral'],
  ['I bought this laptop last month', 'neutral'],
  ['The restaurant opens at nine in the morning', 'neutral'],
  ['The book has twelve chapters', 'neutral'],
  ['The update was released yesterday', 'neutral'],
  ['The hotel is located near the station', 'neutral'],
  ['It uses a standard charging cable', 'neutral'],
  ['The course has weekly assignments', 'neutral'],
]);

export const NEWS_DATASET = ds('news', 'News Classification', 'Headlines in four categories: sports, technology, business, politics.', [
  ['Home team wins the championship final in extra time', 'sports'],
  ['Star striker signs a three year contract with the club', 'sports'],
  ['Cricket captain scores a century in the opening match', 'sports'],
  ['Olympic sprinter breaks the national record', 'sports'],
  ['Tennis champion advances to the semi final', 'sports'],
  ['Coach announces squad for the upcoming tournament', 'sports'],
  ['New smartphone features a faster processor and better camera', 'technology'],
  ['Researchers release an open source language model', 'technology'],
  ['Software update fixes security flaw in popular browser', 'technology'],
  ['Startup unveils a robot that sorts recycling', 'technology'],
  ['Chip maker announces energy efficient processor', 'technology'],
  ['New app uses machine learning to translate speech', 'technology'],
  ['Stock market rises as inflation slows', 'business'],
  ['Company reports record quarterly profit', 'business'],
  ['Central bank keeps interest rates unchanged', 'business'],
  ['Retail sales grow during the festival season', 'business'],
  ['Airline announces merger with regional carrier', 'business'],
  ['Investors cautious ahead of earnings reports', 'business'],
  ['Parliament passes the new education bill', 'politics'],
  ['Prime minister meets foreign leaders at summit', 'politics'],
  ['Opposition party criticises the budget proposal', 'politics'],
  ['Election commission announces dates for state polls', 'politics'],
  ['Minister resigns after policy dispute', 'politics'],
  ['Government launches campaign on voter registration', 'politics'],
]);

export const INTENT_DATASET = ds('intent', 'Intent Recognition', 'Chatbot utterances labelled with user intents.', [
  ['What is the weather like today', 'weather'],
  ['Will it rain tomorrow in Chennai', 'weather'],
  ['Is it going to be sunny this weekend', 'weather'],
  ['How hot will it be this afternoon', 'weather'],
  ['Do I need an umbrella today', 'weather'],
  ['Set an alarm for six in the morning', 'alarm'],
  ['Wake me up at seven thirty', 'alarm'],
  ['Cancel my morning alarm', 'alarm'],
  ['Remind me to wake up early tomorrow', 'alarm'],
  ['Turn off all alarms', 'alarm'],
  ['Play some relaxing music', 'music'],
  ['Put on my workout playlist', 'music'],
  ['Skip this song', 'music'],
  ['Play the latest album by my favourite band', 'music'],
  ['Turn the volume up', 'music'],
  ['Book a table for two at eight', 'booking'],
  ['Reserve a cab to the airport', 'booking'],
  ['I want to book movie tickets for tonight', 'booking'],
  ['Find me a hotel room for Friday', 'booking'],
  ['Schedule a doctor appointment next week', 'booking'],
]);

export const TOPIC_DATASET = ds('topic', 'Topic Classification', 'Sentences about NLP, cooking and space exploration.', [
  ['Tokenization splits text into words or subwords', 'nlp'],
  ['Word embeddings place similar words close together', 'nlp'],
  ['Transformers use self attention to model context', 'nlp'],
  ['A language model predicts the next token', 'nlp'],
  ['Sentiment analysis classifies opinions in reviews', 'nlp'],
  ['Stemming reduces words to a common root', 'nlp'],
  ['Knead the dough and let it rise for an hour', 'cooking'],
  ['Fry the onions until golden brown', 'cooking'],
  ['Add salt and pepper to taste', 'cooking'],
  ['Bake the cake at one hundred eighty degrees', 'cooking'],
  ['Simmer the soup on low heat', 'cooking'],
  ['Chop the vegetables into small cubes', 'cooking'],
  ['The rocket launched the satellite into orbit', 'space'],
  ['Astronauts conducted experiments on the space station', 'space'],
  ['The rover collected rock samples on Mars', 'space'],
  ['A telescope captured images of a distant galaxy', 'space'],
  ['The probe sent data from beyond the planets', 'space'],
  ['The lunar mission landed near the south pole', 'space'],
]);

export const CLASSIFICATION_DATASETS: BuiltinDataset[] = [SPAM_DATASET, SENTIMENT_DATASET, NEWS_DATASET, INTENT_DATASET, TOPIC_DATASET];

/** Corpus for language modelling and word2vec experiments (original text). */
export const LM_CORPUS = `The student reads a book about language. The student writes notes about language models.
A language model predicts the next word. A language model learns from text.
The teacher explains how machines understand language. The teacher writes examples on the board.
Machines learn patterns from data. Machines predict words from context.
The king rules the kingdom. The queen rules the kingdom. The king is a man. The queen is a woman.
The prince is a young man. The princess is a young woman. A man walks in the city. A woman walks in the city.
Paris is the capital of France. Rome is the capital of Italy. Delhi is the capital of India. Tokyo is the capital of Japan.
The cat sleeps on the mat. The dog sleeps on the mat. The cat chases the mouse. The dog chases the ball.
Students learn natural language processing. Students learn machine learning. Students learn deep learning.
The cat drinks milk. The dog drinks water. A cat is an animal. A dog is an animal.`;

export const LM_EVAL_CORPUS = `The student reads notes about language. A language model predicts the next word from context. The dog sleeps on the mat.`;

/** NER gold annotations (character offsets verified by tests). */
export interface NerExample {
  text: string;
  entities: Array<{ text: string; type: EntityType }>;
}
export type EntityType = 'PERSON' | 'ORG' | 'LOC' | 'DATE' | 'TIME' | 'MONEY' | 'PERCENT';

export const NER_EXAMPLES: NerExample[] = [
  { text: 'Priya Sharma joined Infosys in Bangalore on 12 March 2024.', entities: [{ text: 'Priya Sharma', type: 'PERSON' }, { text: 'Infosys', type: 'ORG' }, { text: 'Bangalore', type: 'LOC' }, { text: '12 March 2024', type: 'DATE' }] },
  { text: 'Google announced a $2 billion investment in India on Monday.', entities: [{ text: 'Google', type: 'ORG' }, { text: '$2 billion', type: 'MONEY' }, { text: 'India', type: 'LOC' }, { text: 'Monday', type: 'DATE' }] },
  { text: 'The meeting with Dr. Arjun Mehta starts at 10:30 am in Chennai.', entities: [{ text: 'Arjun Mehta', type: 'PERSON' }, { text: '10:30 am', type: 'TIME' }, { text: 'Chennai', type: 'LOC' }] },
  { text: 'Tata Motors shares rose 4.5% after the announcement in Mumbai.', entities: [{ text: 'Tata Motors', type: 'ORG' }, { text: '4.5%', type: 'PERCENT' }, { text: 'Mumbai', type: 'LOC' }] },
  { text: 'Anna University will publish results in June 2025.', entities: [{ text: 'Anna University', type: 'ORG' }, { text: 'June 2025', type: 'DATE' }] },
];

/** Documents for semantic search / RAG (original text) with labelled queries for evaluation. */
export const KNOWLEDGE_BASE = [
  { id: 'tokenization', title: 'Tokenization', text: 'Tokenization is the process of splitting text into smaller units called tokens. Tokens can be words, subwords or characters. Subword methods such as Byte Pair Encoding build a vocabulary by repeatedly merging the most frequent pair of adjacent symbols. This lets a model represent rare and unseen words as sequences of known pieces.' },
  { id: 'embeddings', title: 'Word Embeddings', text: 'Word embeddings represent words as dense vectors of real numbers. Words that appear in similar contexts receive similar vectors, so the distance between vectors reflects semantic similarity. Word2Vec learns embeddings by predicting context words with the skip-gram or continuous bag of words architecture.' },
  { id: 'attention', title: 'Attention', text: 'The attention mechanism lets a model focus on the most relevant parts of the input. Each token produces a query, a key and a value vector. Attention weights are computed with a softmax over scaled dot products of queries and keys, and the output is a weighted sum of the value vectors.' },
  { id: 'transformer', title: 'Transformer', text: 'The Transformer architecture is built from stacked layers of multi-head self-attention and position-wise feed-forward networks. Residual connections and layer normalization stabilize training. Because attention has no notion of order, positional encodings are added to the token embeddings.' },
  { id: 'rag', title: 'Retrieval-Augmented Generation', text: 'Retrieval-augmented generation combines a retriever with a language model. Documents are split into chunks, embedded and stored in a vector index. At query time the most similar chunks are retrieved and inserted into the prompt so that the model can ground its answer in the retrieved evidence and cite its sources.' },
  { id: 'tfidf', title: 'TF-IDF', text: 'TF-IDF weights a term by how often it appears in a document multiplied by the inverse of how many documents contain it. Common words that appear everywhere receive low weight, while distinctive words receive high weight. TF-IDF vectors are sparse and widely used for keyword search and document classification.' },
  { id: 'sentiment', title: 'Sentiment Analysis', text: 'Sentiment analysis identifies whether a piece of text expresses a positive, negative or neutral opinion. Lexicon methods sum the polarity of known words, while machine learning methods learn from labelled reviews. Negation, sarcasm and domain-specific language make the task difficult.' },
  { id: 'ngram', title: 'N-gram Language Models', text: 'An n-gram language model estimates the probability of the next word from the previous n minus one words. Probabilities are computed from counts in a training corpus. Smoothing techniques such as Laplace smoothing assign some probability to unseen word sequences. Perplexity measures how well the model predicts held-out text.' },
  { id: 'bm25', title: 'BM25', text: 'BM25 is a ranking function used by search engines. It scores documents using term frequency with saturation, inverse document frequency and document length normalization controlled by the parameters k1 and b. BM25 is a strong sparse retrieval baseline.' },
  { id: 'hallucination', title: 'Hallucination', text: 'A hallucination occurs when a language model produces fluent text that is not supported by its input or by facts. Grounding responses in retrieved documents, asking for citations and evaluating groundedness help reduce hallucinations, but cannot eliminate them completely.' },
];

export const RETRIEVAL_EVAL: Array<{ query: string; relevant: string[] }> = [
  { query: 'How are rare words split into subword pieces?', relevant: ['tokenization'] },
  { query: 'dense vectors that capture word meaning', relevant: ['embeddings'] },
  { query: 'queries keys and values softmax weights', relevant: ['attention', 'transformer'] },
  { query: 'why do transformers need positional information', relevant: ['transformer'] },
  { query: 'ground answers in retrieved chunks with citations', relevant: ['rag', 'hallucination'] },
  { query: 'weighting distinctive terms by inverse document frequency', relevant: ['tfidf', 'bm25'] },
  { query: 'how to measure how well a model predicts held-out text', relevant: ['ngram'] },
  { query: 'model produces fluent but unsupported text', relevant: ['hallucination'] },
];

export const SIMILARITY_PAIRS: Array<[string, string]> = [
  ['The cat sat on the mat.', 'A cat was sitting on the mat.'],
  ['Machine learning models learn from data.', 'Models learn patterns from training data.'],
  ['The stock market fell today.', 'I baked a chocolate cake.'],
];

export const QA_EXAMPLES = [
  {
    context: 'The Transformer architecture was introduced in 2017 in the paper "Attention Is All You Need". It replaced recurrence with self-attention, which allows all tokens in a sequence to be processed in parallel. The original model used six encoder layers and six decoder layers.',
    question: 'How many encoder layers did the original Transformer use?',
    answer: 'six',
  },
  {
    context: 'BERT is an encoder-only model pretrained with masked language modeling. During pretraining, about fifteen percent of the input tokens are selected for prediction. GPT models, in contrast, are decoder-only and are trained to predict the next token.',
    question: 'What objective is used to pretrain BERT?',
    answer: 'masked language modeling',
  },
];

export const SUMMARIZATION_TEXT = `Natural language processing is a field of artificial intelligence that helps computers understand human language. Early systems relied on hand-written rules created by linguists. Statistical methods later learned patterns from large collections of text. Machine learning models such as naive Bayes and logistic regression became popular for tasks like spam detection. Deep learning introduced word embeddings and recurrent neural networks that captured more context. The Transformer architecture, based on attention, now powers most modern language models. Large language models trained on enormous datasets can summarize, translate and answer questions. However, these models can still produce incorrect information, so careful evaluation remains essential.`;

export const TOPIC_DOCS = [
  'The striker scored two goals and the team won the league match.',
  'The goalkeeper saved a penalty in the final minutes of the game.',
  'Fans celebrated as the club lifted the championship trophy.',
  'The new processor doubles battery life in thin laptops.',
  'Developers released a software update that improves app performance.',
  'The smartphone camera uses machine learning to enhance photos.',
  'Simmer the tomatoes with garlic and basil to make the sauce.',
  'Bake the bread until the crust turns golden brown.',
  'Whisk the eggs with sugar before folding in the flour.',
];

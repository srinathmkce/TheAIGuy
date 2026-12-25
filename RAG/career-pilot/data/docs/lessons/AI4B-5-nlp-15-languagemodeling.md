---
doc_id: AI4B-5-nlp-15-languagemodeling
title: Language Modeling
doc_type: lesson
source: AI-For-Beginners
license: MIT
url: https://github.com/microsoft/AI-For-Beginners/blob/HEAD/lessons/5-NLP/15-LanguageModeling/README.md
topic: NLP
level: beginner
est_hours: 1.0
competencies: rag-search,nlp
---
# Language Modeling

Semantic embeddings, such as Word2Vec and GloVe, are in fact a first step towards **language modeling** - creating models that somehow *understand* (or *represent*) the nature of the language.

## Training Embeddings

In our previous examples, we used pre-trained semantic embeddings, but it is interesting to see how those embeddings can be trained. There are several possible ideas the can be used:

* **N-Gram** language modeling, when we predict a token by looking at N previous tokens (N-gram)
* **Continuous Bag-of-Words** (CBoW), when we predict the middle token $W_0$ in a token sequence $W_{-N}$, ..., $W_N$.
* **Skip-gram**, where we predict a set of neighboring tokens {$W_{-N},\dots, W_{-1}, W_1,\dots, W_N$} from the middle token $W_0$.

> Image from [this paper](https://arxiv.org/pdf/1301.3781.pdf)

## ✍️ Example Notebooks: Training CBoW model

Continue your learning in the following notebooks:

* Training CBoW Word2Vec with TensorFlow
* Training CBoW Word2Vec with PyTorch

## Training Word2Vec and FastText with Gensim

After writing a training loop yourself, try a library that handles the loop for you. Training Word2Vec and FastText with Gensim, originally contributed by @pravin-python, trains CBoW, skip-gram and FastText embeddings on AG News. It explores similar words, visualizes the vectors, saves and reloads them, and compares frozen and fine-tuned embeddings in a news classifier.

Use Python 3.11 or 3.12 with Gensim 4.4.0. Install this notebook's requirements in a separate environment; the file keeps NumPy 1.26.4 and SciPy 1.17.1 together. Full CPU runs in Linux Docker on 2026-12-12 took 143 seconds with Python 3.11.18 and 151 seconds with Python 3.12.16, using a four-CPU limit and the default data and training settings. These are measurements, not time limits; other machines can take longer. The notebook explains how it handles articles with no known words.

## Conclusion

In the previous lesson we have seen that words embeddings work like magic! Now we know that training word embeddings is not a very complex task, and we should be able to train our own word embeddings for domain specific text if needed.

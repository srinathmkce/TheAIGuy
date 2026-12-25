---
doc_id: INT-DS-text-classification
title: Interview Q and A: Text classification
doc_type: interview
source: data-science-interviews (alexeygrigorev)
license: CC BY 4.0
url: https://github.com/alexeygrigorev/data-science-interviews
topic: Text classification
competencies: ml-fundamentals,nlp
attribution: Questions and answers from github.com/alexeygrigorev/data-science-interviews, CC BY 4.0. Answers are community written, double check them.
---
# Data science interview questions: Text classification

## What is object segmentation? Do you know any architectures for that? (expert)
Object Segmentation is predicting masks. It does not differentiate objects. 
Architectures :
Mask RCNN, UNet

## How can we use machine learning for text classification? ‍ (medium)
Machine learning classification algorithms predict a class based on a numerical feature representation. This means that in order to use machine learning for text classification, we need to extract numerical features from our text data first before we can apply machine learning algorithms. Common approaches to extract numerical features from text data are bag of words, N-grams or word embeddings.

## What is bag of words? How we can use it for text classification? ‍ (medium)
Bag of Words is a representation of text that describes the occurrence of words within a document. The order or structure of the words is not considered. For text classification, we look at the histogram of the words within the text and consider each word count as a feature.

## What are the advantages and disadvantages of bag of words? ‍ (medium)
Advantages:
1. Simple to understand and implement.

Disadvantages:
1. The vocabulary requires careful design, most specifically in order to manage the size, which impacts the sparsity of the document representations.
2. Sparse representations are harder to model both for computational reasons (space and time complexity) and also for information reasons
3. Discarding word order ignores the context, and in turn meaning of words in the document. Context and meaning can offer a lot to the model, that if modeled could tell the difference between the same words differently arranged (“this is interesting” vs “is this interesting”), synonyms (“old bike” vs “used bike”).

## What are N-grams? How can we use them? ‍ (medium)
The function to tokenize into consecutive sequences of words is called n-grams. It can be used to find out N most co-occurring words (how often word X is followed by word Y) in a given sentence.

## What is TF-IDF? How is it useful for text classification? ‍ (medium)
Term Frequency (TF) is a scoring of the frequency of the word in the current document. Inverse Document Frequency(IDF) is a scoring of how rare the word is across documents. It is used in scenario where highly recurring words may not contain as much informational content as the domain specific words. For example, words like “the” that are frequent across all documents therefore need to be less weighted. The TF-IDF score highlights words that are distinct (contain useful information) in a given document.

## Which model would you use for text classification with bag of words features? ‍ (medium)
1. Bag Of Words model
2. Word2Vec Embeddings
3. fastText Embeddings
4. Convolutional Neural Networks (CNN)
5. Long Short-Term Memory (LSTM)
6. Bidirectional Encoder Representations from Transformers (BERT)

## Would you prefer gradient boosting trees model or logistic regression when doing text classification with bag of words? ‍ (medium)
Usually logistic regression is better because bag of words creates a matrix with large number of columns. For a huge number of columns logistic regression is usually faster than gradient boosting trees.

## What are word embeddings? Why are they useful? Do you know Word2Vec? ‍ (medium)
Word Embeddings are vector representations for words. Each word is mapped to one vector, this vector tries to capture some characteristics of the word, allowing similar words to have similar vector representations.  
Word Embeddings helps in capturing the inter-word semantics and represents it in real-valued vectors.  

Word2Vec is a method to construct such an embedding. It takes a text corpus as input and outputs a set of vectors which represents words in that corpus.  

It can be generated using two methods:

- Common Bag of Words (CBOW)
- Skip-Gram

## If you have a sentence with multiple words, you may need to combine multiple word embeddings into one. How would you do it? ‍ (medium)
Approaches ranked from simple to more complex:

1. Take an average over all words
2. Take a weighted average over all words. Weighting can be done by inverse document frequency (idf part of tf-idf).
3. Use ML model like LSTM or Transformer.

## Would you prefer gradient boosting trees model or logistic regression when doing text classification with embeddings? ‍ (medium)
Gradient boosting trees (GBTs) are generally a better choice than logistic regression for text classification with embeddings. This is because GBTs are able to learn more complex relationships between the features in the data, including the features extracted from the embeddings.

Logistic regression is a linear model, which means that it can only learn linear relationships between the features. This can be a limitation for text classification, where the relationships between the features are often complex and non-linear.

GBTs, on the other hand, are able to learn non-linear relationships between the features by combining multiple decision trees. This allows GBTs to learn more complex patterns in the data, which can lead to better performance on text classification tasks.

In addition, GBTs are more robust to outliers and noise in the data than logistic regression. This can be important for text classification tasks, where the data can be noisy and imbalanced.

Overall, GBTs are a better choice than logistic regression for text classification with embeddings, especially when the data is noisy or imbalanced. However, it is important to consider the computational cost and interpretability of GBTs before using them.

## How can you use neural nets for text classification? (expert)
Here is a general overview of how to use neural nets for text classification:

Preprocess the text: This includes cleaning the text by removing stop words, punctuation, and other irrelevant symbols. It may also involve converting the text to lowercase and stemming or lemmatizing the words.
Represent the text as a vector: This can be done using a variety of methods, such as one-hot encoding or word embeddings.
Build the neural net: The neural net architecture will depend on the specific text classification task. However, a typical architecture will include an embedding layer, one or more hidden layers, and an output layer.
Train the neural net: The neural net is trained by feeding it labeled examples of text data. The neural net will learn to adjust its parameters in order to minimize the loss function, which is typically the cross-entropy loss function.
Evaluate the neural net: Once the neural net is trained, it can be evaluated on a held-out test set to assess its performance.
Here are some specific examples of how neural nets can be used for text classification:
Sentiment analysis, Spam detection, Topic classification, Language identification

Neural nets have achieved state-of-the-art results on many text classification tasks. However, they can be computationally expensive to train and deploy.

---
doc_id: INT-DS-dimensionality-reduction
title: Interview Q and A: Dimensionality reduction
doc_type: interview
source: data-science-interviews (alexeygrigorev)
license: CC BY 4.0
url: https://github.com/alexeygrigorev/data-science-interviews
topic: Dimensionality reduction
attribution: Questions and answers from github.com/alexeygrigorev/data-science-interviews, CC BY 4.0. Answers are community written, double check them.
---
# Data science interview questions: Dimensionality reduction

## When would you choose K-means and when DBScan? ‍ (medium)
* DBScan is more robust to noise.
* DBScan is better when the amount of clusters is difficult to guess.
* K-means has a lower complexity, i.e. it will be much faster, especially with a larger amount of points.

## What is the curse of dimensionality? Why do we care about it? ‍ (medium)
Data in only one dimension is relatively tightly packed. Adding a dimension stretches the points across that dimension, pushing them further apart. Additional dimensions spread the data even further making high dimensional data extremely sparse. We care about it, because it is difficult to use machine learning in sparse spaces.

## Do you know any dimensionality reduction techniques? ‍ (medium)
* Singular Value Decomposition (SVD)
* Principal Component Analysis (PCA)
* Linear Discriminant Analysis (LDA)
* T-distributed Stochastic Neighbor Embedding (t-SNE)
* Autoencoders
* Fourier and Wavelet Transforms

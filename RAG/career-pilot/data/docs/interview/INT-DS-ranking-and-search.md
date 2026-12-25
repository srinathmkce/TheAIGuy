---
doc_id: INT-DS-ranking-and-search
title: Interview Q and A: Ranking and search
doc_type: interview
source: data-science-interviews (alexeygrigorev)
license: CC BY 4.0
url: https://github.com/alexeygrigorev/data-science-interviews
topic: Ranking and search
attribution: Questions and answers from github.com/alexeygrigorev/data-science-interviews, CC BY 4.0. Answers are community written, double check them.
---
# Data science interview questions: Ranking and search

## What’s singular value decomposition? How is it typically used for machine learning? ‍ (medium)
* Singular Value Decomposition (SVD) is a general matrix decomposition method that factors a matrix X into three matrices L (left singular values), Σ (diagonal matrix) and R^T (right singular values).
* For machine learning, Principal Component Analysis (PCA) is typically used. It is a special type of SVD where the singular values correspond to the eigenvectors and the values of the diagonal matrix are the squares of the eigenvalues. We use these features as they are statistically descriptive.
* Having calculated the eigenvectors and eigenvalues, we can use the Kaiser-Guttman criterion, a scree plot or the proportion of explained variance to determine the principal components (i.e. the final dimensionality) that are useful for dimensionality reduction.

## What is precision and recall at k? ‍ (medium)
Precision at k and recall at k are evaluation metrics for ranking algorithms. Precision at k shows the share of relevant items in the first *k* results of the ranking algorithm. And Recall at k indicates the share of relevant items returned in top *k* results out of all correct answers for a given query.

Example:
For a search query "Car" there are 3 relevant products in your shop. Your search algorithm returns 2 of those relevant products in the first 5 search results.
Precision at 5 = # num of relevant products in search result / k = 2/5 = 40%
Recall at 5 = # num of relevant products in search result / # num of all relevant products = 2/3 = 66.6%

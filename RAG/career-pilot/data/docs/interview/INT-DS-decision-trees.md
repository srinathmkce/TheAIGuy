---
doc_id: INT-DS-decision-trees
title: Interview Q and A: Decision trees
doc_type: interview
source: data-science-interviews (alexeygrigorev)
license: CC BY 4.0
url: https://github.com/alexeygrigorev/data-science-interviews
topic: Decision trees
competencies: ml-fundamentals
attribution: Questions and answers from github.com/alexeygrigorev/data-science-interviews, CC BY 4.0. Answers are community written, double check them.
---
# Data science interview questions: Decision trees

## Can we use L2 regularization for feature selection? ‍ (medium)
No, Because L2 regularization does not make the weights zero but only makes them very very small. L2 regularization can be used to solve multicollinearity since it stabilizes the model.

## What are the decision trees? (easy)
This is a type of supervised learning algorithm that is mostly used for classification problems. Surprisingly, it works for both categorical and continuous dependent variables. 

In this algorithm, we split the population into two or more homogeneous sets. This is done based on most significant attributes/ independent variables to make as distinct groups as possible.

A decision tree is a flowchart-like tree structure, where each internal node (non-leaf node) denotes a test on an attribute, each branch represents an outcome of the test, and each leaf node (or terminal node) holds a value for the target variable.

Various techniques : like Gini, Information Gain, Chi-square, entropy.

## How do we train decision trees? ‍ (medium)
1. Start at the root node.
2. For each variable X, find the set S_1 that minimizes the sum of the node impurities in the two child nodes and choose the split {X*,S*} that gives the minimum over all X and S.
3. If a stopping criterion is reached, exit. Otherwise, apply step 2 to each child node in turn.

## What are the main parameters of the decision tree model? (easy)
* maximum tree depth
* minimum samples per leaf node
* impurity criterion

## How do we handle categorical variables in decision trees? ‍ (medium)
Some decision tree algorithms can handle categorical variables out of the box, others cannot. However, we can transform categorical variables, e.g. with a binary or a one-hot encoder.

## What are the benefits of a single decision tree compared to more complex models? ‍ (medium)
* easy to implement
* fast training
* fast inference
* good explainability

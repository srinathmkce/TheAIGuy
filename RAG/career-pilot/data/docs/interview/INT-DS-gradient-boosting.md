---
doc_id: INT-DS-gradient-boosting
title: Interview Q and A: Gradient boosting
doc_type: interview
source: data-science-interviews (alexeygrigorev)
license: CC BY 4.0
url: https://github.com/alexeygrigorev/data-science-interviews
topic: Gradient boosting
competencies: math
attribution: Questions and answers from github.com/alexeygrigorev/data-science-interviews, CC BY 4.0. Answers are community written, double check them.
---
# Data science interview questions: Gradient boosting

## What happens when we have correlated features in our data? ‍ (medium)
In random forest, since random forest samples some features to build each tree, the information contained in correlated features is twice as much likely to be picked than any other information contained in other features. 

In general, when you are adding correlated features, it means that they linearly contains the same information and thus it will reduce the robustness of your model. Each time you train your model, your model might pick one feature or the other to "do the same job" i.e. explain some variance, reduce entropy, etc.

## What is gradient boosting trees? ‍ (medium)
Gradient boosting is a machine learning technique for regression and classification problems, which produces a prediction model in the form of an ensemble of weak prediction models, typically decision trees.

## What’s the difference between random forest and gradient boosting? ‍ (medium)
1. Random Forests builds each tree independently while Gradient Boosting builds one tree at a time.
   2. Random Forests combine results at the end of the process (by averaging or "majority rules") while Gradient Boosting combines     results along the way.

## Is it possible to parallelize training of a gradient boosting model? How to do it? ‍ (medium)
Yes, different frameworks provide different options to make training faster, using GPUs to speed up the process by making it highly parallelizable.For example, for XGBoost <i>tree_method = 'gpu_hist'</i> option makes training faster by use of GPUs.

## Feature importance in gradient boosting trees  —  what are possible options? ‍ (medium)
With CatBoost you can use implemented method get_feature_importance for getting SHAP values. https://arxiv.org/abs/1905.04610v1

It allows to understand how excluding features helps to provide better results. Higher value is better.

Also you can add random noise column to your data (with normal distribution), calculate feature importance and exclude all features below noise importance.

## What are the main parameters in the gradient boosting model? ‍ (medium)
There are many parameters, but below are a few key defaults.
* learning_rate=0.1 (shrinkage).
* n_estimators=100 (number of trees).
* max_depth=3.
* min_samples_split=2.
* min_samples_leaf=1.
* subsample=1.0.

## How do you approach tuning parameters in XGBoost or LightGBM? (expert)
Depending upon the dataset, parameter tuning can be done manually or using hyperparameter optimization frameworks such as optuna and hyperopt. In manual parameter tuning, we need to be aware of max-depth, min_samples_leaf and min_samples_split so that our model does not overfit the data but try to predict generalized characteristics of data (basically keeping variance and bias low for our model).

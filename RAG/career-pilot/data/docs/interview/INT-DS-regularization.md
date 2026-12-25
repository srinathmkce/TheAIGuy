---
doc_id: INT-DS-regularization
title: Interview Q and A: Regularization
doc_type: interview
source: data-science-interviews (alexeygrigorev)
license: CC BY 4.0
url: https://github.com/alexeygrigorev/data-science-interviews
topic: Regularization
attribution: Questions and answers from github.com/alexeygrigorev/data-science-interviews, CC BY 4.0. Answers are community written, double check them.
---
# Data science interview questions: Regularization

## What is "curse of dimensionality"? ‍ (medium)
The curse of dimensionality is an issue that arises when working with high-dimensional data. It is often said that "the curse of dimensionality" is one of the main problems with machine learning. The curse of dimensionality refers to the fact that, as the number of dimensions (features) in a data set increases, the number of data points required to accurately learn the relationships between those features increases exponentially.

A simple example where we have a data set with two features, x1 and x2. If we want to learn the relationship between these two features, we need to have enough data points so that we can accurately estimate the parameters of that relationship. However, if we add a third feature, x3, then the number of data points required to accurately learn the relationships between all three features increases exponentially. This is because there are now more parameters to estimate, and the number of data points needed to accurately estimate those parameters increases exponentially with the number of parameters.

Simply put, the curse of dimensionality basically means that the error increases with the increase in the number of features.

## What happens to our linear regression model if we have three columns in our data: x, y, z  —  and z is a sum of x and y? ‍ (medium)
We would not be able to perform the regression. Because z is linearly dependent on x and y so when performing the regression $`{X}^{T}{X}`$ would be a singular (not invertible) matrix.

## What happens to our linear regression model if the column z in the data is a sum of columns x and y and some random noise? ‍ (medium)
It creates a situation known as multicollinearity. Multicollinearity occurs when two or more independent variables in a regression model are highly correlated, leading to issues in the estimation of the regression coefficients. The issue arises because the variables X and Y will be highly correlated, making it difficult for the model to distinguish the individual effects of X and Y on the dependent variable Z. To address it, feature selection, PCA or regularization techniques (L2) may be used.

## What is regularization? Why do we need it? (easy)
Regularization is used to reduce overfitting in machine learning models. It helps the models to generalize well and make them robust to outliers and noise in the data.

## Which regularization techniques do you know? ‍ (medium)
There are mainly two types of regularization,
1. L1 Regularization (Lasso regularization) - Adds the sum of absolute values of the coefficients to the cost function. $`\lambda\sum_{i=1}^{n} \left | w_i \right |`$
2. L2 Regularization (Ridge regularization) - Adds the sum of squares of coefficients to the cost function. $`\lambda\sum_{i=1}^{n} {w_{i}}^{2}`$

* Where $`\lambda`$ determines the amount of regularization.

## What kind of regularization techniques are applicable to linear models? ‍ (medium)
AIC/BIC, Ridge regression, Lasso, Elastic Net, Basis pursuit denoising, Rudin–Osher–Fatemi model (TV), Potts model, RLAD,
Dantzig Selector,SLOPE

## How does L2 regularization look like in a linear model? ‍ (medium)
L2 regularization adds a penalty term to our cost function which is equal to the sum of squares of models coefficients multiplied by a lambda hyperparameter. This technique makes sure that the coefficients are close to zero and is widely used in cases when we have a lot of features that might correlate with each other.

## How do we select the right regularization parameters? (easy)
Regularization parameters can be chosen using a grid search, for example https://scikit-learn.org/stable/modules/linear_model.html has one formula for the implementing for regularization, alpha in the formula mentioned can be found by doing a RandomSearch or a GridSearch on a set of values and selecting the alpha which gives the least cross validation or validation error.

## What’s the effect of L2 regularization on the weights of a linear model? ‍ (medium)
L2 regularization penalizes larger weights more severely (due to the squared penalty term), which encourages weight values to decay toward zero.

## How L1 regularization looks like in a linear model? ‍ (medium)
L1 regularization adds a penalty term to our cost function which is equal to the sum of modules of models coefficients multiplied by a lambda hyperparameter. For example, cost function with L1 regularization will look like: $`\sum_{i=0}^{N} (y_i - \sum_{j=0}^{M} x_{ij} * w_j)+\lambda\sum_{j=0}^{M} \left | w_j \right |`$

## What’s the difference between L2 and L1 regularization? ‍ (medium)
- Penalty terms: L1 regularization uses the sum of the absolute values of the weights, while L2 regularization uses the sum of the weights squared.
- Feature selection: L1 performs feature selection by reducing the coefficients of some predictors to 0, while L2 does not.
- Computational efficiency: L2 has an analytical solution, while L1 does not.
- Multicollinearity: L2 addresses multicollinearity by constraining the coefficient norm.

## Can we have both L1 and L2 regularization components in a linear model? ‍ (medium)
Yes, elastic net regularization combines L1 and L2 regularization.

## What’s the interpretation of the bias term in linear models? ‍ (medium)
Bias is simply, a difference between predicted value and actual/true value. It can be interpreted as the distance from the average prediction and true value i.e. true value minus mean(predictions). But dont get confused between accuracy and bias.

## How do we interpret weights in linear models? ‍ (medium)
Without normalizing weights or variables, if you increase the corresponding predictor by one unit, the coefficient represents on average how much the output changes. By the way, this interpretation still works for logistic regression - if you increase the corresponding predictor by one unit, the weight represents the change in the log of the odds.

If the variables are normalized, we can interpret weights in linear models like the importance of this variable in the predicted result.

## If a weight for one variable is higher than for another  —  can we say that this variable is more important? ‍ (medium)
Yes - if your predictor variables are normalized.

Without normalization, the weight represents the change in the output per unit change in the predictor. If you have a predictor with a huge range and scale that is used to predict an output with a very small range - for example, using each nation's GDP to predict maternal mortality rates - your coefficient should be very small. That does not necessarily mean that this predictor variable is not important compared to the others.

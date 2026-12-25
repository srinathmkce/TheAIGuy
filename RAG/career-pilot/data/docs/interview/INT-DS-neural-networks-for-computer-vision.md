---
doc_id: INT-DS-neural-networks-for-computer-vision
title: Interview Q and A: Neural networks for computer vision
doc_type: interview
source: data-science-interviews (alexeygrigorev)
license: CC BY 4.0
url: https://github.com/alexeygrigorev/data-science-interviews
topic: Neural networks for computer vision
competencies: computer-vision,deep-learning
attribution: Questions and answers from github.com/alexeygrigorev/data-science-interviews, CC BY 4.0. Answers are community written, double check them.
---
# Data science interview questions: Neural networks for computer vision

## Can you tell us how you approach the model training process? ‍ (medium)
- Data Preparation: Clean the data, scale features, and split it into Train, Validation, and Test sets. After this, choose the architecture & hyperparameters for the model.
- Train & Monitor: Run forward passes, compute loss, and update weights via backpropagation while tracking both training and validation loss.
- Tuning & Regularization: Adjust hyperparameters and apply Dropout, Weight Decay, or Early Stopping to prevent overfitting. Then, evaluate the final model on the unseen test set to check real-world performance.

## How we can use neural nets for computer vision? ‍ (medium)
Neural nets used in the area of computer vision are generally Convolutional Neural Networks(CNN's). You can learn about convolutions below. It appears that convolutions are quite powerful when it comes to working with images and videos due to their ability to extract and learn complex features. Thus CNN's are a go-to method for any problem in computer vision.

## What’s a convolutional layer? ‍ (medium)
The idea of the convolutional layer is the assumption that the information needed for making a decision often is spatially close and thus, it only takes the weighted sum over nearby inputs. It also assumes that the networks’ kernels can be reused for all nodes, hence the number of weights can be drastically reduced. To counteract only one feature being learnt per layer, multiple kernels are applied to the input which creates parallel channels in the output. Consecutive layers can also be stacked to allow the network to find more high-level features.

## Why do we actually need convolutions? Can’t we use fully-connected layers for that? ‍ (medium)
A fully-connected layer needs one weight per inter-layer connection, which means the number of weights which needs to be computed quickly balloons as the number of layers and nodes per layer is increased.

## What’s pooling in CNN? Why do we need it? ‍ (medium)
Pooling is a technique to downsample the feature map. It allows layers which receive relatively undistorted versions of the input to learn low level features such as lines, while layers deeper in the model can learn more abstract features such as texture.

## How does max pooling work? Are there other pooling techniques? ‍ (medium)
Max pooling is a technique where the maximum value of a receptive field is passed on in the next feature map. The most commonly used receptive field is 2 x 2 with a stride of 2, which means the feature map is downsampled from N x N to N/2 x N/2. Receptive fields larger than 3 x 3 are rarely employed as too much information is lost. 

Other pooling techniques include:

* Average pooling, the output is the average value of the receptive field.
* Min pooling, the output is the minimum value of the receptive field.
* Global pooling, where the receptive field is set to be equal to the input size, this means the output is equal to a scalar and can be used to reduce the dimensionality of the feature map.

## Are CNNs resistant to rotations? What happens to the predictions of a CNN if an image is rotated? (expert)
CNNs are not resistant to rotation by design. However, we can make our models resistant by augmenting our datasets with different rotations of the raw data. The predictions of a CNN will change if an image is rotated and we did not augment our dataset accordingly. A demonstration of this occurence can be seen in [this video](https://www.youtube.com/watch?v=VO1bQo4PXV4), where a CNN changes its predicted class between a duck and a rabbit based on the rotation of the image.

## What are augmentations? Why do we need them? (easy)
Augmentations are an artifical way of expanding the existing datasets by performing some transformations, color shifts or many other things on the data. It helps in diversifying the data and even increasing the data when there is scarcity of data for a model to train on.

## What kind of augmentations do you know? (easy)
There are many kinds of augmentations which can be used according to the type of data you are working on some of which are geometric and numerical transformation, PCA, cropping, padding, shifting, noise injection etc.

## How to choose which augmentations to use? ‍ (medium)
Augmentations really depend on the type of output classes and the features you want your model to learn. For eg. if you have mostly properly illuminated images in your dataset and want your model to predict poorly illuminated images too, you can apply channel shifting on your data and include the resultant images in your dataset for better results.

## What kind of CNN architectures for classification do you know? (expert)
Image Classification
* Inception v3
* Xception 
* DenseNet
* AlexNet
* VGG16
* ResNet
* SqueezeNet
* EfficientNet
* MobileNet

The last three are designed so they use smaller number of parameters which is helpful for edge AI.

## What is transfer learning? How does it work? ‍ (medium)
Given a source domain D_S and learning task T_S, a target domain D_T and learning task T_T, transfer learning aims to help improve the learning of the target predictive function f_T in D_T using the knowledge in D_S and T_S, where D_S ≠ D_T,or T_S ≠ T_T. In other words, transfer learning enables to reuse knowledge coming from other domains or learning tasks.

In the context of CNNs, we can use networks that were pre-trained on popular datasets such as ImageNet. We then can use the weights of the layers that learn to represent features and combine them with a new set of layers that learns to map the feature representations to the given classes. Two popular strategies are either to freeze the layers that learn the feature representations completely, or to give them a smaller learning rate.

## What is object detection? Do you know any architectures for that? (expert)
Object detection is finding Bounding Boxes around objects in an image. 
Architectures :
YOLO, Faster RCNN, Center Net

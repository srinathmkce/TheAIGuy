---
doc_id: AI4B-4-computervision-12-segmentation
title: Segmentation
doc_type: lesson
source: AI-For-Beginners
license: MIT
url: https://github.com/microsoft/AI-For-Beginners/blob/HEAD/lessons/4-ComputerVision/12-Segmentation/README.md
topic: ComputerVision
level: beginner
est_hours: 1.0
competencies: computer-vision
---
# Segmentation

We have previously learned about Object Detection, which allows us to locate objects in the image by predicting their *bounding boxes*. However, for some tasks we do not only need bounding boxes, but also more precise object localization. This task is called  **segmentation**.

## Segmentation for Medical Imaging

In this lesson, we will see the segmentation in action by training the network to recognize human nevi (also known as moles) on medical images. The image source is the PH2 dermoscopic image database, described in [Mendonça and colleagues' 2013 paper](https://doi.org/10.1109/EMBC.2013.6610779). The previous archive link is unavailable, and a current authorized download and its terms have not been verified. See the dataset setup note in either notebook before proceeding. This dataset contains 200 images of three classes: typical nevus, atypical nevus, and melanoma. All images also contain a corresponding **mask** that outlines the nevus.

> ✅ This technique is particularly appropriate for this type of medical imaging, but what other real-world applications could you envision?

> Image from the PH2 Database

We will train a model to segment any nevus from its background.

## ✍️ Exercises: Semantic Segmentation

Open the notebooks below to learn more about different semantic segmentation architectures, practice working with them, and see them in action.

* Semantic Segmentation Pytorch
* Semantic Segmentation TensorFlow

## Conclusion

Segmentation is a very powerful technique for image classification, moving beyond bounding boxes to pixel-level classification. It is a technique used in medical imaging, among other applications.

## 🚀 Challenge

Body segmentation is just one of the common tasks that we can do with images of people. Another important tasks include **skeleton detection** and **pose detection**. Try out [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose) library to see how pose detection can be used.

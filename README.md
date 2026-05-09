# Cognitive Load Classification using MLP

This notebook implements a machine learning pipeline for classifying cognitive load levels using a Multi-Layer Perceptron (MLP) neural network.

## Project Overview

The goal of this exercise is to design, train, compare, and evaluate different MLP models for predicting cognitive load from behavioral, physiological, and EEG-inspired features.

The dataset is synthetically generated and simulates measurements from cognitive experiments such as the N-Back Task or Stroop Task.

The target variable is `cognitive_load`, with three classes:

- `0`: Low Cognitive Load
- `1`: Medium Cognitive Load
- `2`: High Cognitive Load

## Features

The model uses the following input features:

- `reaction_time`
- `accuracy`
- `pupil_diameter`
- `heart_rate`
- `eeg_theta`
- `eeg_alpha`
- `eeg_beta`
- `response_confidence`
- `task_difficulty`
- `previous_error`

These features represent behavioral performance, physiological response, and simplified EEG-based indicators of cognitive load.

## Main Steps

1. Generate a synthetic cognitive load dataset
2. Inspect the dataset and class distribution
3. Analyze feature changes across cognitive load levels
4. Split the data into training, validation, and test sets
5. Standardize the input features using `StandardScaler`
6. Build multiple MLP model architectures
7. Train and compare the models
8. Plot loss and accuracy learning curves
9. Select the best-performing model
10. Evaluate the final model on the test set
11. Report classification metrics and confusion matrix
12. Plot multi-class ROC curves
13. Provide a short cognitive interpretation of the results

## Models

Several MLP architectures are compared by changing:

- Number of hidden layers
- Number of neurons
- Activation function
- Dropout rate
- Batch normalization
- Learning rate
- Number of training epochs

A custom model is also included to balance performance, model complexity, and interpretability.

## Evaluation

The models are evaluated using:

- Training and validation accuracy
- Training and validation loss
- Test accuracy
- Classification report
- Confusion matrix
- ROC curve and AUC score

The final selected model is evaluated only once on the test set to avoid biased model selection.

## Cognitive Interpretation

The results are interpreted from a cognitive science perspective. Features such as reaction time, accuracy, pupil diameter, EEG theta power, EEG alpha power, and task difficulty are expected to be strongly related to cognitive load.

In general, higher cognitive load is associated with slower responses, lower accuracy, larger pupil diameter, increased theta activity, reduced alpha activity, and lower response confidence.

## Requirements

The notebook uses the following Python libraries:

```python
numpy
pandas
matplotlib
scikit-learn
tensorflow

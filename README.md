# Job Career Level Classification

An NLP-based machine learning project that predicts job career levels from job-related text and categorical features.

## Overview

This project builds an end-to-end classification pipeline using text feature extraction, categorical encoding, feature selection, class balancing, and Random Forest.

## Dataset

The dataset contains job-related information including:

- `title`
- `description`
- `location`
- `function`
- `industry`

**Target variable:**

- `career_level`

## Machine Learning Pipeline

```text
Dataset
   ↓
Train/Test Split
   ↓
SMOTEN
   ↓
TF-IDF + One-Hot Encoding
   ↓
Chi-Square Feature Selection
   ↓
Random Forest Classifier
   ↓
GridSearchCV
   ↓
Classification Report
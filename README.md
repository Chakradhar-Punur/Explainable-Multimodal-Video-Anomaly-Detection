# MDM: Massive Data Mining Project

## Multimodal Explainable Video Anomaly Detection

This repository implements a **Multimodal Deep Model (MDM)** for **explainable anomaly detection in long, untrimmed surveillance videos**, developed as part of the **Massive Data Mining** course at Rutgers University.

The system fuses **spatiotemporal video features** with **language-based semantic representations** using a lightweight **cross-attention–based fusion architecture**, enabling accurate detection, temporal localization, and interpretable explanations of anomalous events.

## Motivation

Surveillance anomaly detection is challenging due to:
- Long untrimmed videos with sparse anomalies  
- Extreme class imbalance  
- Lack of interpretability in vision-only models  

To address these issues, this project combines **motion cues** and **natural language descriptions**, allowing the model to reason about *what happens* and *why it is anomalous*.

## Dataset:

We use the **UCA (UCF-Crime Annotation) dataset**, which augments UCF-Crime with sentence-level temporal annotations.

[Kaggle Dataset](https://www.kaggle.com/datasets/vigneshwar472/ucaucf-crime-annotation-dataset)

## Method Overview

**Inputs**
- Pre-extracted **I3D video features** (motion, frozen)
- **DistilBERT text embeddings** from sentence annotations (frozen)

**Fusion**
- Linear projection into a shared latent space  
- **Cross-attention** between video and text features  

**Outputs**
- Binary anomaly probability  
- Temporal localization (start/end timestamps)  
- Explainability via attention and gradient-based analysis

## Results (UCA Validation Set)

- **Frame-level AUC:** ~0.93  
- **Low false positive rate at high recall**  
- Multimodal fusion significantly outperforms vision-only baselines  
- Removing language or attention leads to major performance drops

## Project Video
[Presentation Video](https://rutgersconnect-my.sharepoint.com/:v:/g/personal/mg2338_scarletmail_rutgers_edu/IQBs8a1-E9B1RLj8JNnQ_3-uAfHkAVwM6Y00wUID5tOkowQ?e=OSbtUB&nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJTdHJlYW1XZWJBcHAiLCJyZWZlcnJhbFZpZXciOiJTaGFyZURpYWxvZy1MaW5rIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXcifX0%3D)

## Project Slides
[Google Slides link](https://docs.google.com/presentation/d/1l_zXJHDKW6nj3nqURBxmr5cRGMw6gHpY3uCUzE8yE8k/edit?usp=sharing)

## Team
- Meghana Gottapu
- Mohammed Najeebuddin Quadri
- Chakradhar Reddy Punur

## Note
This repository focuses on fusion architecture and explainability.
Large files (videos, features, checkpoints) are intentionally excluded.

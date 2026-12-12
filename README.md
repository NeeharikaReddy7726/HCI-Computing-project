# Neuro-GRAPE: Group-Robust Adaptive Pretraining for Heterogeneous EEG and MEG Representations

## Overview

Neuro-GRAPE is a research project that investigates robust neural representation learning across heterogeneous Electroencephalography (EEG) and Magnetoencephalography (MEG) recordings.

EEG and MEG datasets differ in sensor configurations, acquisition systems, participant characteristics, and recording distributions. When training a shared representation model across these heterogeneous groups, conventional uniform sampling or fixed data mixtures may lead to uneven performance, where certain groups perform significantly worse than others.

Neuro-GRAPE explores adaptive domain-level and task-level weighting to improve worst-group performance while maintaining competitive average downstream performance.

The project combines ideas from BrainOmni, DoReMi, and GRAPE within a common EEG/MEG representation-learning pipeline.

## Team Members

This research project was collaboratively developed by:

| S. No. | Name |
|---|---|
| 1 | Drisha Chauhan |
| 2 | Nihali Khaire |
| 3 | Neeharika Tera |
| 4 | Meghna Pawle |
| 5 | Jidnyasa Bhosale |

### Faculty Mentor

**Dr. Sudhakar Mishra**  
Department of Artificial Intelligence

The project was carried out under the guidance and supervision of Dr. Sudhakar Mishra.

## Research Objectives

- Develop a shared representation-learning pipeline for heterogeneous EEG and MEG recordings.
- Implement sensor-aware neural tokenisation for recordings with different sensor layouts.
- Explore self-supervised masked-token pretraining.
- Investigate adaptive domain-level and task-level data weighting.
- Compare uniform sampling, fixed mixtures, DoReMi, GRAPE, and Neuro-GRAPE configurations.
- Evaluate average and worst-group downstream performance.
- Analyse the relationship between representation quality and data-mixture weighting.

## Proposed Methodology

The Neuro-GRAPE pipeline consists of the following major stages:

### 1. EEG/MEG Data Preprocessing

- Loading EEG and MEG recordings using MNE-Python.
- Channel selection and sensor metadata extraction.
- Signal filtering and resampling.
- Temporal window construction.
- Signal normalisation.

### 2. Sensor-Aware Representation Learning

The representation pipeline incorporates:

- Sensor position, orientation, and sensor-type encoding.
- Temporal SEANet encoding.
- Cross-attention with latent source queries.
- Residual Vector Quantisation (RVQ).
- Discrete neural token generation.

### 3. Masked-Token Pretraining

A spatial-temporal Criss-Cross Transformer is used to learn contextual representations through masked-token prediction.

This enables the model to learn meaningful representations from heterogeneous neural recordings.

### 4. Adaptive Data Weighting

The project investigates two complementary weighting mechanisms:

- **Domain-level weighting (α):** Inspired by DoReMi, this mechanism adjusts the contribution of different data groups.
- **Task-level weighting (z):** Inspired by GRAPE, this mechanism considers task-level learning progress and gradient alignment.

Neuro-GRAPE investigates combining these mechanisms to improve the balance between average and worst-group performance.

### 5. Downstream Evaluation

The learned representations are evaluated using downstream classification tasks.

The primary evaluation measures include:

- Balanced Accuracy (BACC).
- Average downstream accuracy.
- Worst-group downstream accuracy.
- AUROC, where applicable.
- Group-wise and task-wise performance diagnostics.

## Jupyter Notebook Implementation

The complete implementation is maintained in a single Jupyter Notebook rather than being distributed across multiple Python modules.

**Notebook:** `Neuro_GRAPE_Colab_v3_MNE (1).ipynb`

The implementation covers the following functional stages:

| Stage | Implementation |
|---|---|
| Environment Setup | Required imports, configuration, device selection and experiment settings |
| Dataset Loading | EEG/MEG recording loading and dataset preparation |
| Signal Preprocessing | Filtering, resampling, channel processing and temporal window construction |
| Sensor Encoding | Sensor position, orientation and type representations |
| Temporal Encoding | SEANet-based temporal feature extraction |
| Cross-Attention | Latent-query cross-attention for representation learning |
| Vector Quantisation | Residual Vector Quantisation and discrete token generation |
| Transformer Pretraining | Spatial-temporal Criss-Cross Transformer and masked-token learning |
| Baseline Experiments | Uniform sampling and fixed-mixture configurations |
| Adaptive Weighting | DoReMi-inspired domain weighting and GRAPE-inspired task weighting |
| Neuro-GRAPE Experiments | Combined domain/task weighting configurations |
| Downstream Evaluation | Group-wise, task-wise and aggregate performance evaluation |
| Result Analysis | Performance comparisons, mixture-weight analysis and experimental visualisations |

*These are functional implementation stages, not a claim that every item is an exact Markdown cell heading in the notebook.*

## Experimental Configurations

The reported Stage 3 pilot evaluates the following nine neural pretraining configurations:

1. Uniform baseline
2. EEG-heavy
3. MEG-heavy
4. DoReMi only
5. GRAPE Cosine
6. GRAPE Inner Product
7. Neuro-GRAPE Standard
8. Neuro-GRAPE Fixed z
9. Neuro-GRAPE Balanced Frequency

The reported comparison consists of three random seeds: 42, 101 and 2024.

A Bandpower + Ridge classifier is also evaluated as a separate classical baseline.

## Reported Pilot Results

The following table presents the reported Stage 3 pilot results (mean balanced accuracy across three seeds).

| Method | Average BACC (%) | Worst-group BACC (%) |
|---|---:|---:|
| Bandpower + Ridge | 67.37 | 56.27 |
| Uniform | 53.74 | 46.57 |
| EEG-heavy | 51.98 | 44.17 |
| MEG-heavy | 51.57 | 38.37 |
| DoReMi | 53.34 | 37.87 |
| GRAPE Cosine | 51.67 | 47.51 |
| GRAPE Inner Product | 56.53 | 46.20 |
| Neuro-GRAPE Standard | 51.26 | 43.53 |
| Neuro-GRAPE Fixed z | 50.69 | 42.23 |
| Neuro-GRAPE Balanced Frequency | 55.39 | 46.52 |

### Key Observations

- GRAPE Cosine achieved the highest reported worst-group BACC among the neural pretraining configurations.
- GRAPE Inner Product achieved the highest reported average BACC among the neural configurations.
- Neuro-GRAPE Balanced Frequency achieved a worst-group BACC of 46.52%, compared with 37.87% for DoReMi.
- The results suggest that adaptive weighting strategies can influence the balance between average and worst-group performance.

These are preliminary pilot findings and should not be interpreted as evidence of statistical superiority or population-level generalisation.

## Repository Structure

```text
HCI-Computing-project/
│
├── Research paper/
│   │
│   ├── figures/
│   │   ├── fig1.png
│   │   ├── fig2.png
│   │   └── fig3.png
│   │
│   ├── main.tex
│   ├── Supporting LaTeX files
│   └── Other report components
│
├── Neuro_GRAPE_Colab_v3_MNE (1).ipynb
│
└── README.md
```

The research paper folder contains the LaTeX source files and figures used to compile the project report.

The Jupyter Notebook contains the consolidated implementation and experimental workflow.

## Running the Notebook

The implementation is provided as a Jupyter Notebook and can be opened using Google Colab or a compatible Jupyter environment.

General execution steps:

1. Clone or download this repository.
2. Open `Neuro_GRAPE_Colab_v3_MNE (1).ipynb`.
3. Set up the required environment and dependencies.
4. Configure the dataset paths and experiment settings.
5. Execute the notebook cells in sequence.
6. Examine the generated evaluation metrics and visualisations.

Dataset availability and configuration are required for reproducing the experiments.

## Research References

The project draws methodological inspiration from the following research works:

- **BrainOmni:** Neural representation learning and sensor-aware tokenisation.
- **DoReMi:** Optimizing data mixtures using domain-level reweighting.
- **GRAPE:** Gradient-based adaptive data mixture optimisation across multiple tasks.

These works provide the conceptual foundation for the representation-learning and adaptive-weighting components explored in Neuro-GRAPE.

## Research Paper

The complete research report, including the methodology, related work, experimental design, results, limitations and future directions, is available in the `Research paper/` directory.

The LaTeX source files and associated figures are maintained alongside the compiled research document.

## Limitations and Future Work

- Expand experiments using larger and more diverse EEG/MEG datasets.
- Validate participant-disjoint evaluation protocols.
- Investigate cross-dataset transfer and representation generalisation.
- Conduct additional ablation studies for domain and task weighting.
- Evaluate adaptive weighting across multiple random seeds.
- Improve reproducibility through saved experiment configurations, dataset manifests and checkpoints.

---

**Project:** Neuro-GRAPE  
**Domain:** Artificial Intelligence | Deep Learning | EEG/MEG Representation Learning | Adaptive Data Weighting  
**Implementation:** Python, PyTorch, MNE-Python, Jupyter Notebook  
**Research Documentation:** LaTeX

# Project 7 — Centralized vs. Federated Learning

> A data-flow and privacy comparison of centralized and federated machine learning, using synthetic hospital data.

**Course:** Security and Privacy, Medicine / Big Data  
**University:** Sétif 1 University  
**Academic Year:** 2026–2027

---

## Overview

This Python simulation compares two approaches for training a shared diabetes-prediction model across multiple hospitals:

| Approach | How it works | Data leaves the hospital? |
|---|---|---|
| **Centralized learning** | Hospitals send their raw records to one central server, which trains the model | Yes |
| **Federated learning** | Hospitals train locally and send model weights to a server that averages them | No |

The program models a communication process, counts the transferred values and estimated bytes, reports model accuracy, and prints a side-by-side comparison.

> [!NOTE]
> This is a simulation only. It uses synthetic patient data and does not establish a real network connection.

---

## Features

- Generates reproducible synthetic patient data
- Supports multiple hospital data distributions
- Implements logistic-regression training from scratch
- Simulates centralized and federated training
- Counts scalar values and estimated bytes transferred
- Compares test accuracy for both approaches

---

## Project Structure

```text
project 7/
├── project-7.py    # Simulation entry point
└── README.MD     # Project documentation
```

---

## Requirements

- Python 3
- NumPy

Install NumPy if it is not already available:

```bash
pip install numpy
```

---

## Getting Started

From the project directory, run:

```bash
python project.py
```

The program prints the federated model's accuracy after every round, followed by a final comparison table.

---

## Experiment Parameters

The main simulation parameters are defined near the top of `project.py`:

| Parameter | Default | Description |
|---|---:|---|
| `N_HOSPITALS` | `3` | Number of participating hospitals |
| `N_PATIENTS` | `1000` | Synthetic patients generated per hospital |
| `ROUNDS` | `10` | Number of federated training rounds |
| `LOCAL_STEPS` | `20` | Local training steps per hospital in each round |
| `LR` | `0.5` | Logistic-regression learning rate |
| `BYTES_PER_NUMBER` | `8` | Estimated size of each transmitted number |

You can change these constants to observe how communication and training behave under different configurations.

---

## Current Scenario

The simulation uses three hospital datasets with slight feature-distribution shifts:

1. One centralized training run using all collected data
2. Ten federated rounds
3. Twenty local training steps per hospital per round

Centralized learning generally requires less federated communication, while federated learning keeps raw patient records at their source. The reported transfer totals compare data and model-parameter communication separately.

---

## Limitations

- The data and network behavior are synthetic and simplified
- The model does not include encryption or secure aggregation
- Model weights can still reveal information about local data
- A malicious hospital could poison the shared model
- Heterogeneous, or non-IID, hospital data can reduce federated-learning performance
- Communication costs are estimated from scalar counts rather than a real protocol

---

## Authors

| Family Name | First Name |
|---|---|
| BOUKELKOUL | Mohamed Amine |
| SBAI | Hacen |
| TALBI | Khadidja |

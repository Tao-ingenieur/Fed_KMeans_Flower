# Scripts for Federated Learning with Flower

This repository contains scripts and setup instructions for running federated learning using the [Flower](https://flower.dev) framework. 
Three client selection strategies are supported: **Full**, **Random**, and **Adaptive**.

---

## 1. One-Time Setup Scripts

Run these once before starting experiments.  
- **`installFlower.sh`** — Guide to install Flower and Git on a VM.  
- **`make_mnist_dirichlet.py`** — Splits the MNIST dataset into non-IID partitions using Dirichlet distribution and saves it to: /data/MNIST/dirichlet


---
### 2. 
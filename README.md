# Mining Patterns in Clinical 12-Lead ECGs (PTB-XL)

CS505 final project. A data-mining study of the PTB-XL dataset that asks:
**what patterns link patient characteristics, ECG signal measurements and
cardiac diagnoses, and which features matter most?**

## Dataset

[PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) (PhysioNet, v1.0.3):
21,799 clinical 10-second 12-lead ECGs from 18,869 patients, labelled by
cardiologists. This project uses the 100 Hz recordings and the 5 diagnostic
superclasses: NORM, MI, STTC, CD, HYP.

> Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I.,
> Samek, W., & Schaeffter, T. (2020). PTB-XL, a large publicly available
> electrocardiography dataset. *Scientific Data*, 7, 154.

## Pipeline

| Step | Script | Output |
| --- | --- | --- |
| 1. Feature table | `src/build_features.py` | `data/features.csv` |
| 2. Exploration | `src/explore.py` | `figures/*.png`, `results/dataset_summary.csv` |
| 3. Clustering and association rules | `src/mine_patterns.py` | cluster and rule figures, `results/rules_*.csv`, `results/cluster_*.csv` |
| 4. Classical models and feature importance | `src/train_models.py` | model, ROC and importance figures, `results/model_*.csv` |

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download and unzip PTB-XL (1.7 GB) into `data/ptb-xl/`, then:

```powershell
python src/build_features.py --data-dir data/ptb-xl
python src/explore.py
python src/mine_patterns.py --k 3
python src/train_models.py
python src/train_models.py --signal-only   # ablation: no age or sex
```

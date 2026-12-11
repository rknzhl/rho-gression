# ρ-gression

ρ-gression estimates phase in a multichannel signal from a few complete calibration cycles. It learns a mean phase curve and uses recent samples to estimate phase as the signal arrives.

![From time series to phase estimates](assets/graphical_abstract.png)

## Run the experiments

Use Python 3.9–3.12. See [Data](data/README.md) for the inputs to the ECG and accelerometer notebooks.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

| Notebook | Experiment |
| --- | --- |
| [Synthetic signals](notebooks/01_synthetic.ipynb) | Ellipse, circle, and weak harmonic |
| [Fourier series](notebooks/05_fourier.ipynb) | Baselines, changes in cycle length, and axis rotations |
| [ECG](notebooks/02_ecg.ipynb) | Phase estimates at annotated peaks in LUDB and QT Database |
| [Accelerometer](notebooks/03_motion.ipynb) | Phase trajectories for walking, squats, and arm waves |

Notebooks save tables and figures to `results/`.

# MARS-DDG

This folder is self-contained for training and evaluating MARS-DDG.

## Setup

```bash
conda env create -f environment.yml
conda activate MARS-DDG
```

## One-command Run

Windows:

```bat
run.bat
```

Linux/macOS:

```bash
bash run.sh
```

You can pass training arguments through the run script:

```bat
run.bat --dataset SKEMPI_v2 --device cuda --pre_epoch 2000 --max_epoch 10000
```

The default data directory is `mars_ddg/data`, and outputs are written to `results`.

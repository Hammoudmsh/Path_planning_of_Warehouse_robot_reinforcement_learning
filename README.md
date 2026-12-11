# Warehouse Robot Path Planning with Q-Learning

This repository contains research code for grid based warehouse robot path planning with reinforcement learning. The implementation includes Q-learning, SARSA, and Expected SARSA agents, map examples, benchmark map data, and a Jupyter notebook.

## Repository contents

- `train.py` — primary training and benchmark script. It runs Q-learning, SARSA, and Expected SARSA experiments.
- `train1.py` — an earlier/alternate training implementation retained from the project.
- `Q-learning.ipynb` — interactive notebook; it is intentionally included.
- `Qparsing_file.py`, `utilis_map.py` — command-line parsing, map loading, and plotting helpers.
- `maps/` — sample grid maps used by the training scripts.
- `data/data_2/` — benchmark environments and reference paths, organized by map size and type.
- `generate_maps.py`, `download_data.py` — map/data utility scripts.
- `test.py` — plotting/inspection helper for previously generated benchmark summaries.
- `Qtrain.bat`, `SARSAtrain.bat` — example Windows command scripts.

## Requirements

Use Python 3.9 or newer. Create an isolated environment, then install the packages:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch installation can depend on your operating system and CUDA setup. If the PyTorch wheel selected by `requirements.txt` does not match your machine, install the appropriate build from the [official PyTorch instructions](https://pytorch.org/get-started/locally/).

## Run a training example

Run commands from the repository root so relative map and output paths resolve correctly:

```bash
python train.py --TRAIN 1 --MAP_NAME maps/map010x10.txt --GOAL 8 9 --EPISODS_NUM 1000
```

`EPISODS_NUM` is the option spelling used by the current script. Training writes plots, arrays, and summaries into a timestamped `Article/` directory. This is generated output and is excluded from Git by `.gitignore`.

To run the benchmark path in `train.py` against the bundled 10×10 dataset, use:

```bash
python train.py --TRAIN 0 --SIZE 10 --MAPS_NUM 3 --EPISODS_NUM 100
```

The benchmark uses `data/data_2/maze_10x10_rnd/` by default. Change `--SIZE` to a size present in `data/data_2/` to use another random-map set. Benchmark runs can take a long time as the number of maps and episodes increases.

The training script accepts options including `--ALGORITHM`, `--TRAIN`, `--MAP_NAME`, `--SIZE`, `--MAPS_NUM`, `--EPISODS_NUM`, `--EPSILON`, `--DISCOUNT_FACTOR`, `--LEARNING_RATE`, `--START`, and `--GOAL`. For the complete defaults, see `Qparsing_file.py`.

## Data

The included benchmark data contains obstacle maps (`inputs.dat`), start maps (`s_maps.dat`), goal maps (`g_maps.dat`), and reference paths (`outputs*.dat`). Each row encodes one environment as a flattened grid. `maze_15x15_multi` has multiple reference path files and does not provide start and goal map files. See `data/data_2/ReadMe.txt` for the dataset layout.

The data is also available from the [dataset provider](https://alexandria.physik3.uni-goettingen.de/downloads/tk_icra_2020/data_2.zip). `download_data.py` downloads and extracts it, but the data is already included here; rerun the downloader only if you need to restore it.

## GitHub preparation

This clean copy omits the original `Article/` experiment results, `references/`, `OLD/`, and `HELP/` directories. `.gitignore` also excludes generated results, Python/Jupyter caches, temporary files, local IDE settings, and downloaded archives. The benchmark dataset is included and not ignored because the benchmark code reads it. Some data files are large, so check the size of your GitHub push before publishing.

No license has been added. Add a license only after deciding how you want others to use and redistribute this work.

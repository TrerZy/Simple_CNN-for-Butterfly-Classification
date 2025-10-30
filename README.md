# Butterfly Classification Training Script

This repository contains code for training a butterfly classification model. Below is a detailed guide on how to use the training script.

## Requirements

Ensure all dependencies are installed by running:
```bash
pip install -r requirements.txt
```

## Directory Structure

```
.
├── train.py           # Main training
├── dataset.py         # Dataset handling
├── model.py           # Model definition
├── utils.py           # Utility functions
├── requirements.txt   # Required dependencies
└── run.sh             # Script to reproduce experiments
```

## Usage

### Download dataset

To download the butterfly dataset, visit this website:
```
https://cloud.tsinghua.edu.cn/d/570a8737f6f740f1bb89/
```

### Run Command

You can reproduce my experiment by running:
```bash
python train.py --data-dir "./ButterflyClassificationDataset" --save-dir "./results" --epochs 50 --lr-warmup-epochs 4 --lr 1e-3 --min-lr 5e-5 --weight-decay 1e-4 --batch-size 32 --img-size 256 --seed 42
```

or simply running:
```bash
bash run.sh
```

"--data-dir" should point to the actual location of your dataset.
"--save-dir" allows you to customize the path for saving results; by default, it will be created in the current directory and will automatically generate the folder if the path does not exist.

### Key Arguments

You can also customize the training process using the following arguments:

| Argument               | Type    | Default Value                      | Description                                  |
|------------------------|---------|------------------------------------|----------------------------------------------|
| `--seed`               | int     | 42                                 | Random seed for reproducibility              |
| `--epochs`             | int     | 10                                 | Total number of training epochs              |
| `--lr-warmup-epochs`   | int     | 0                                  | Number of epochs for linear lr warmup        |
| `--batch-size`         | int     | 32                                 |  Batch size for training                     |
| `--img-size`           | int     | 224                                | The size to which images are resized         |
| `--num-workers`        | int     | 4                                  | Number of workers for data loading           |
| `--weight-decay`       | float   | 1e-4                               | Weight decay for optimizer                   |
| `--lr`                 | float   | 1e-3                               | Maximun learning rate                        |
| `--min-lr`             | float   | 0.0                                | Minimum lr for scheduler and warmup start    |
| `--data-dir`           | str     | `./ButterflyClassificationDataset` | Path to the dataset directory                |
| `--save-dir`           | str     | `./results`                        | Directory to save checkpoints and results    |
| `--load-ckpt`          | str     | None                               | Path to load a pre-trained checkpoint        |

## Output

Training results will be saved in a directory structure like:
```
results/
└── runX/                 # X is the run number (auto-incremented)
    ├── best_model.pt     # Model with best validation accuracy
    ├── model_epochN.pt   # Model after N epochs (final epoch)
    ├── metrics.jsonl     # Training metrics per epoch
    ├── evaluation_report.txt # Final evaluation report
    └── metrics_plot.png  # Plot of training/validation metrics
```

The metrics include training loss, training accuracy, validation loss, validation accuracy, and learning rate for each epoch.
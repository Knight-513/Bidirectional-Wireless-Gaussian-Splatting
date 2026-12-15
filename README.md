# BiWGS: Bidirectional Wireless Gaussian Splatting

A PyTorch and Taichi implementation of BiWGS for channel knowledge map modelling.

## Environment

The following GPU software versions were used for the verified environment:

| Component | Version |
| --- | --- |
| Python | 3.10 |
| PyTorch | 2.3.1 |
| Torchvision | 0.18.1 |
| CUDA runtime used by PyTorch | 11.8 |
| cuDNN | 8.7.0 |
| Taichi | 1.7.3 |

An NVIDIA 4090 is used.

## Installation

Activate an environment with the PyTorch, Torchvision, CUDA, and cuDNN versions listed above, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

## Datasets

The Bedroom, Conference, and Office datasets were generated using NVIDIA Sionna. For more details, please refer to the [official Sionna documentation](https://nvlabs.github.io/sionna/).

The three datasets are included under `src/`:

```text
src/
├── Bedroom/
├── Conference/
├── Office/
└── scenarios/
```

The default configuration, `train_config/training_para.yaml`, uses the Bedroom dataset:

```yaml
dataset_path: src/Bedroom
pointcloud_ply_path: src/scenarios/Bedroom.ply
```

To use another dataset, update these two paths in the configuration.

## Training

Run from the repository root:

```bash
python 3DGSradiomap_train.py --train_config=train_config/training_para.yaml
```

## Evaluation

After training, run:

```bash
python 3DGSradiomap_train.py --train_config=train_config/training_para.yaml --eval
```

Training outputs and evaluation results are stored in the directory specified by `summary-writer-log-dir` in the configuration, which defaults to `logs/result/test1`.

## Acknowledgments

We thank the authors of [taichi_3d_gaussian_splatting](https://github.com/wanmeihuali/taichi_3d_gaussian_splatting) for sharing their work. Portions of the code in this repository are borrowed and adapted from their implementation.

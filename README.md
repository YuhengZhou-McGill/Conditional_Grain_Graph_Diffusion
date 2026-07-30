# Conditional Grain-Graph Diffusion for Property-Guided Inverse Design of Polycrystalline Microstructures

Code and selected data accompanying the manuscript **“Conditional grain-graph diffusion for property-guided inverse design of polycrystalline microstructures”** (Zhou et al.).

## Requirements

- Python 3.12 or newer
- PyTorch
- PyTorch Geometric
- NumPy

## Repository layout

| Path | Description |
|---|---|
| `01_grain_diffusion_forward_train.py` | Trains the forward stress GNN |
| `02_grain_diffusion_diffusion_train.py` | Trains the conditional diffusion model |
| `03_grain_diffusion_condition_50.py` | Generates, evaluates, and ranks conditioned candidates |
| `grain_diffusion_config.py` | Paths, hyperparameters, targets, and ranking weights |
| `grain_diffusion_forward_core.py` | Forward-GNN architecture and training utilities |
| `grain_diffusion_diffusion_core.py` | Diffusion schedule, denoiser, and sampling utilities |
| `grain_diffusion_conditioning.py` | Conditional generation and candidate selection |
| `grain_diffusion_bor_utils.py` | Local BOR-consistency calculations |
| `grain_diffusion_utils.py` | Shared graph, feature, rotation, and data utilities |
| `graphs/` | 200-graph demonstration subset and corresponding labels |
| `forward/` | Output directory for demonstration forward-model training |
| `diffusion/` | Output directory for demonstration diffusion-model training |
| `conditioning/` | Output directory for conditional-generation results |
| `paper/paper_graphs/` | 50 starting graphs used in the primary conditional-generation analysis |
| `paper/paper_forward/` | Trained forward-GNN checkpoint used in the manuscript |
| `paper/paper_diffusion/` | Trained diffusion-model checkpoint used in the manuscript |

## License

The MIT License applies to the source code; see `LICENSE`. Rights and permissions for the included derived graph data and trained model artifacts should be determined from the cited source-data publication. Contact the corresponding author with questions concerning reuse or redistribution of these artifacts.

## Citation

If you use this repository, please cite the accompanying manuscript. Full citation information will be added after publication.

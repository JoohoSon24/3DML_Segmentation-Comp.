# CS479: 3D Point Cloud Instance Segmentation

**KAIST · Machine Learning for 3D Data · Spring 2026**

A team coursework project for finding **Nubzuki objects in indoor 3D point clouds**. The task is instance segmentation: label background points as `0` and assign a separate positive ID to each target object, even when several appear in the same scene.

The project combines synthetic training-scene generation with a **SoftGroup-based segmentation pipeline** and an adapter for the course evaluation interface. It preserves the team's implementation and development notes; contributions include Jaeuk Kim's synthetic-data tooling, SoftGroup integration, and training/environment work, alongside the team's shared code and course-provided framework.

![Course task illustration: a Nubzuki object within an indoor scene](assets/figures/nubjuki.png)

*Task illustration retained from the challenge materials, not a model prediction or evaluation result.*

## Approach

```text
MultiScan train/validation scenes + reference object mesh
  → synthesize scenes with transformed target instances
  → save point clouds, colors, normals, and instance labels
  → train the challenge-local SoftGroup adaptation
  → predict a separate point mask for each instance
  → decode masks to the course's per-point instance IDs
```

- **Synthetic scenes:** [`dataset_tools/generate_synthetic_dataset.py`](dataset_tools/generate_synthetic_dataset.py) inserts the reference mesh into source scenes, with randomized scale, orientation, color, and placement. The development work includes stacked placements, scene-spacing-aware sampling, manifests, and GLB/PLY debug exports.
- **Model integration:** [`softgroup/`](softgroup) contains the challenge-local SoftGroup adaptation, including its Nubzuki loader. [`model.py`](model.py) bridges the course feature representation and SoftGroup's voxelized inference path, then decodes predicted masks into point-wise labels.
- **Scale handling:** the course loader normalizes scenes. The adapter estimates local point spacing and restores a configured characteristic spacing before metric-sensitive grouping. This restores a sampling-distance convention, not the original absolute room dimensions. See [characteristic-unit rescaling](Read/characteristic_unit_rescaling.md).
- **Evaluation:** [`evaluate.py`](evaluate.py) matches predicted and ground-truth instances and computes challenge-style F1 at IoU thresholds. A training/validation observation is distinct from an official hidden-test result.

## Explore the repository

| Path | Purpose |
| --- | --- |
| [`model.py`](model.py) | `initialize_model(ckpt_path, device, ...)` and `run_inference(model, features, ...) -> [B, N]` |
| [`dataset.py`](dataset.py), [`evaluate.py`](evaluate.py) | Course-style data loading and evaluation entry points |
| [`train.py`](train.py) | Python training entry point with configuration/data/output overrides |
| [`softgroup/data/nubzuki.py`](softgroup/data/nubzuki.py) | Synthetic-scene loading, labels, and preprocessing for SoftGroup |
| [`configs/softgroup/`](configs/softgroup) | Model, dataset, augmentation, and inference configurations |
| [`dataset_tools/`](dataset_tools) | Generation, spacing survey, format conversion, and debug visualization |
| [`README_SoftGroup_cu124_install.md`](README_SoftGroup_cu124_install.md) | Detailed environment and custom CUDA-extension build instructions |
| [`Read/`](Read) | Challenge brief, design notes, integration history, and remaining questions |

## Environment and data

Start with the [CUDA 12.4 installation guide](README_SoftGroup_cu124_install.md). It records the project's Linux environment: Python 3.10, PyTorch 2.5.1, CUDA 12.4, and `spconv-cu124`, together with dependency versions and the local CUDA/C++ extension build. The retained compiled extension is environment-specific; rebuild it for a different Python/PyTorch/CUDA ABI rather than assuming compatibility.

Full MultiScan source scenes, generated datasets, trained checkpoints, and run outputs are not supplied as a ready-to-run experiment by this repository. The generation workflow expects locally obtained MultiScan object-instance-segmentation data and the retained reference mesh, [`assets/sample.glb`](assets/sample.glb). The course permits train/validation source splits for training and reserves its test split for evaluation.

From a configured Linux environment, the existing convenience scripts expose the generation, training, and evaluation workflow:

```bash
# SOURCE_ROOT is your local MultiScan object-instance-segmentation directory.
SOURCE_ROOT=/path/to/multiscan/object_instance_segmentation \
  bash generate_nubzuki_synth_dataset_x2.sh

# These use the generated train/val layout by default.
bash train_nubzuki_softgroup_x2.sh
CKPT_PATH=/path/to/trained_checkpoint.pth \
  bash evaluate_nubzuki_softgroup_x2.sh
```

Read each script's environment overrides before running: dataset roots, configuration, work directories, and checkpoints are explicit inputs. Evaluation requires a trained checkpoint. The Python entry points remain available directly for the course-style interface; the Bash scripts are convenience wrappers.

## Development record and limitations

The retained notes report end-to-end training and local validation, but this README does not establish an official competition score or a freshly reproduced result. Synthetic sampling realism, dense/stacked instances, and normalization/grouping compatibility were important development questions. See [dataset-generation progress](Read/dataset_generation_progress.md) and the [testing notes](Read/testing_plan.md).

Some planning documents describe earlier states: for example, [migration_status.md](Read/migration_status.md) says Bash scripts were removed, while the current tree includes later workflow wrappers. Use the actual code and current installation guide for entry points; treat dated plans as research history. No training, GPU inference, or extension rebuild was performed for this documentation update.

## Credits and sources

- **Course:** KAIST CS479, *Machine Learning for 3D Data*, Spring 2026. The local course background and retained [challenge brief](Read/3d-segmentation-challenge.md) informed this overview.
- **Framework and assets:** the course-provided evaluation interface, reference object, and challenge instructions underlie the task; this repository adapts the model and data pipeline to that interface.
- **Model:** [SoftGroup](https://github.com/thangvubk/SoftGroup), *SoftGroup for Instance Segmentation on 3D Point Clouds*, supplies the underlying method and implementation adapted here.
- **Scene data:** MultiScan supplies the indoor-scene background used by the course task and synthetic-data pipeline. Dataset access and reuse remain subject to its terms.

This is a shared team project, not a claim of sole authorship or ownership of the upstream model, framework, or datasets. Existing source attributions and third-party terms remain applicable.

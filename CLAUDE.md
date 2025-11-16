# ControlNet - AI Assistant Guide

## Project Overview

**ControlNet** is the official PyTorch implementation of "Adding Conditional Control to Text-to-Image Diffusion Models" (ICCV 2023). This project enables precise spatial control over Stable Diffusion image generation using various conditioning inputs like edges, depth maps, human poses, and segmentation maps.

### Key Innovation
The core breakthrough is a neural network architecture that adds conditional control without destroying pre-trained diffusion models. This is achieved through:
- **Locked Copy**: Preserves original SD weights (no gradients computed)
- **Trainable Copy**: Learns the new conditional control
- **Zero Convolutions**: 1×1 convolutions initialized to zero, ensuring no distortion before training

### Research Paper
- **Title**: Adding Conditional Control to Text-to-Image Diffusion Models
- **Authors**: Lvmin Zhang, Anyi Rao, Maneesh Agrawala
- **Published**: IEEE International Conference on Computer Vision (ICCV) 2023
- **ArXiv**: https://arxiv.org/abs/2302.05543

## Repository Structure

```
ControlNet/
├── annotator/          # Detection models (Canny, HED, MIDAS, OpenPose, etc.)
│   ├── canny/         # Canny edge detector
│   ├── hed/           # HED boundary detector
│   ├── midas/         # Depth estimation
│   ├── mlsd/          # M-LSD line detection
│   ├── openpose/      # Human pose detection
│   └── uniformer/     # Semantic segmentation
├── cldm/              # ControlNet core implementation
│   ├── cldm.py        # Main ControlNet and ControlledUnetModel classes
│   ├── ddim_hacked.py # Modified DDIM sampler
│   ├── logger.py      # Training image logger
│   └── model.py       # Model creation utilities
├── ldm/               # Latent Diffusion Model base (from SD)
│   ├── models/        # Diffusion models and DDPM implementation
│   ├── modules/       # UNet, attention, and VAE modules
│   └── data/          # Dataset utilities
├── models/            # Model configuration files
│   ├── cldm_v15.yaml  # ControlNet + SD1.5 config
│   └── cldm_v21.yaml  # ControlNet + SD2.1 config
├── docs/              # Documentation
│   ├── train.md       # Training tutorial
│   ├── annotator.md   # Annotation guide
│   ├── low_vram.md    # Memory optimization
│   └── faq.md         # Frequently asked questions
├── test_imgs/         # Sample test images
├── gradio_*.py        # Web UI demos for each control method
├── tutorial_*.py      # Training tutorials
└── tool_*.py          # Model conversion utilities
```

## Architecture Details

### ControlNet Structure

```
Input Image → ControlNet Encoder (trainable copy of SD encoder)
                    ↓
              Zero Convolutions (initialized to 0)
                    ↓
Original SD Encoder (locked) + Control Signals → SD Decoder → Output
```

### Key Components

1. **ControlledUnetModel** (`cldm/cldm.py:22`)
   - Modified UNet that accepts control signals
   - Integrates control at each resolution level
   - Supports `only_mid_control` mode for faster training

2. **ControlNet** (`cldm/cldm.py:48`)
   - Trainable network that processes condition images
   - Mirrors SD encoder architecture
   - Outputs control signals via zero convolutions

3. **ControlLDM** (`cldm/cldm.py:308`)
   - Wrapper around Latent Diffusion Model
   - Manages control signal integration
   - Handles low VRAM mode

### Zero Convolution Explained

**Why it works**: Even though weights start at zero, gradients are non-zero!
- For `y = wx + b` where `w=0` and `x≠0`:
- `∂y/∂w = x ≠ 0` (gradient flows!)
- `∂y/∂b = 1 ≠ 0`
- After one iteration, `w` becomes non-zero
- See `docs/faq.md:1` for mathematical proof

## Available Control Methods

### 1. Canny Edge (`gradio_canny2image.py`)
- **Use Case**: Sharp edge control, architectural rendering
- **Detector**: OpenCV Canny edge detection
- **Parameters**: Low/high threshold (default: 100/200)

### 2. M-LSD Lines (`gradio_hough2image.py`)
- **Use Case**: Straight line detection, room layouts, buildings
- **Detector**: M-LSD line segment detector
- **Best For**: Geometric structures

### 3. HED Boundary (`gradio_hed2image.py`)
- **Use Case**: Soft edges, recoloring, stylizing
- **Detector**: HED (Holistically-Nested Edge Detection)
- **Preserves**: Fine details in input images

### 4. User Scribbles (`gradio_scribble2image.py`)
- **Use Case**: Creative control from rough sketches
- **Input**: Hand-drawn scribbles
- **Interactive**: `gradio_scribble2image_interactive.py`

### 5. Fake Scribbles (`gradio_fake_scribble2image.py`)
- **Use Case**: Automatic scribble generation from images
- **Benefit**: No manual drawing required

### 6. Human Pose (`gradio_pose2image.py`)
- **Use Case**: Character posing, figure generation
- **Detector**: OpenPose
- **Note**: Hand pose disabled in production model

### 7. Semantic Segmentation (`gradio_seg2image.py`)
- **Use Case**: Scene composition, precise region control
- **Protocol**: ADE20K segmentation
- **Detector**: Uniformer

### 8. Depth Map (`gradio_depth2image.py`)
- **Use Case**: 3D structure preservation
- **Detector**: MiDaS depth estimation
- **Resolution**: Full 512×512 (vs SD2's 64×64)

### 9. Normal Map (`gradio_normal2image.py`)
- **Use Case**: Geometric detail preservation
- **Better Than Depth**: Preserves fine surface details
- **Computed**: From MiDaS depth + threshold

## Setup Instructions

### Environment Setup

```bash
# Create conda environment
conda env create -f environment.yaml
conda activate control

# Dependencies include:
# - Python 3.8.5
# - PyTorch 1.12.1 + CUDA 11.3
# - Gradio 3.16.2
# - PyTorch Lightning 1.5.0
# - Transformers, einops, opencv, etc.
```

### Download Models

1. **Base Stable Diffusion Models**:
   - SD 1.5: [v1-5-pruned.ckpt](https://huggingface.co/runwayml/stable-diffusion-v1-5)
   - SD 2.1: [v2-1_512-ema-pruned.ckpt](https://huggingface.co/stabilityai/stable-diffusion-2-1-base)
   - Place in `./models/`

2. **ControlNet Pretrained Models**:
   - Download from [HuggingFace](https://huggingface.co/lllyasviel/ControlNet)
   - 9 models: canny, depth, hed, mlsd, normal, openpose, scribble, seg, etc.
   - Place in `./models/`

3. **Detection Models**:
   - Download all detectors from same HuggingFace page
   - Place in `./annotator/ckpts/`
   - Includes: HED, MiDaS, OpenPose, Uniformer, etc.

### Low VRAM Mode (8GB GPUs)

Edit `config.py`:
```python
save_memory = True
```

This enables memory optimizations including sliced attention.

## Usage Guide

### Running Gradio Demos

```bash
# Canny edge control
python gradio_canny2image.py

# Depth control
python gradio_depth2image.py

# Human pose control
python gradio_pose2image.py

# Any of the 9 available demos...
```

Access at `http://localhost:7860` (or `0.0.0.0:7860`)

### Automatic Annotation

```bash
python gradio_annotator.py
```

Provides UI for batch annotation with all detectors. Modify the script for custom batch processing.

### Training Your Own ControlNet

#### Step 1: Prepare Dataset

Dataset format (see Fill50K example):
```
training/your_dataset/
├── prompt.json          # {"source": "source/1.png", "target": "target/1.png", "prompt": "..."}
├── source/              # Control images (edges, depth, etc.)
│   └── *.png
└── target/              # Target images
    └── *.png
```

#### Step 2: Create Dataset Loader

See `tutorial_dataset.py` for example:
```python
class MyDataset(Dataset):
    def __getitem__(self, idx):
        return dict(
            jpg=target,      # Target image, normalized to [-1, 1]
            txt=prompt,      # Text prompt
            hint=source      # Control image, normalized to [0, 1]
        )
```

#### Step 3: Initialize ControlNet

```bash
# For SD 1.5
python tool_add_control.py ./models/v1-5-pruned.ckpt ./models/control_sd15_ini.ckpt

# For SD 2.1
python tool_add_control_sd21.py ./models/v2-1_512-ema-pruned.ckpt ./models/control_sd21_ini.ckpt
```

#### Step 4: Train

Edit `tutorial_train.py`:
```python
resume_path = './models/control_sd15_ini.ckpt'
batch_size = 4
learning_rate = 1e-5
sd_locked = True           # Keep SD frozen
only_mid_control = False   # Use all control layers
```

Run training:
```bash
python tutorial_train.py
```

**Expected Timeline**: "Sudden converge" at 3k-7k steps (~50 min on 40GB GPU)

### Training Parameters

#### `sd_locked` (default: True)
- **True**: Only train ControlNet, SD stays frozen (SAFE)
- **False**: Also train SD output blocks (DANGEROUS - may degrade SD)
- Use False for: Medical images, specific styles, very large datasets
- If unlocking: Use lower LR (2e-6)

#### `only_mid_control` (default: False)
- **True**: Only control at middle layer (faster, less detail)
- **False**: Control at all 13 layers (slower, more precise)
- Useful for: Limited compute, global context learning
- Can toggle during training

### Gradient Accumulation Strategy

**Key Insight**: "Sudden converge" always happens at a specific step count.

**Better approach**: Increase batch size via gradient accumulation
- Instead of: 3k steps converge, then 87k more steps
- Do: 30× accumulation, 3k steps (90k real steps), then converge

**Recommended**: Logic batch size of 64-128 works well for most tasks

### Guess Mode (Non-Prompt Mode)

Enable in Gradio UI or set `guess_mode=True`:
```python
# Recommended settings
ddim_steps = 50
guidance_scale = 3-5
```

**Capabilities**:
- Generates images with NO text prompts
- ControlNet "guesses" content from control map
- Produces creative, varied interpretations
- Useful for SOTA automatic pipelines (with BLIP captions)

### Transferring to Community Models

```bash
python tool_transfer_control.py \
  ./models/control_sd15_canny.pth \
  ./models/your_community_model.ckpt \
  ./models/control_community_canny.pth
```

Or use [Mikubill's A1111 WebUI Plugin](https://github.com/Mikubill/sd-webui-controlnet) for plug-and-play.

## Development Status

### ✅ Completed

- [x] Core ControlNet architecture implementation
- [x] 9 production-ready control methods with pretrained models
- [x] Training infrastructure and tutorials
- [x] Low VRAM optimization mode
- [x] Gradio web interfaces for all methods
- [x] Automatic annotation tools
- [x] Model transfer utilities
- [x] Guess Mode (non-prompt generation)
- [x] Published ICCV 2023 paper
- [x] Community integrations (A1111 WebUI, Diffusers, HuggingFace)

### 🚧 In Progress

- [ ] **ControlNet 1.1 Integration**: New models released in [separate repo](https://github.com/lllyasviel/ControlNet-v1-1-nightly), pending merge after validation
- [ ] Improved interactive drawing UI (current Gradio limitations)
- [ ] Batch annotation processing scripts
- [ ] Better 8GB GPU support with automatic optimizations

### 📋 Planned

- [ ] Multiple ControlNet composition (experimental in WebUI plugin)
- [ ] Precomputed ControlNet optimization (45% speedup)
- [ ] Lighter architecture variants (MLP, shallow encoders)
- [ ] Anime line drawing model (pending risk evaluation)
- [ ] More comprehensive documentation
- [ ] Advanced training guides

### ⚠️ Known Issues

1. **Gradio UI Limitations**:
   - Interactive canvas is buggy ([gradio#3166](https://github.com/gradio-app/gradio/issues/3166))
   - Drawing area size customization difficult
   - Manual workaround: Use external tools (MS Paint) then upload

2. **8GB GPU Training**:
   - Challenging without expert memory optimization
   - Requires: Low VRAM mode + batch_size=1 + gradient accumulation
   - May need xformers or sliced attention

3. **Batch Processing**:
   - No built-in scripts for batch annotation
   - `gradio_annotator.py` is readable and modifiable
   - Users must implement custom batch loops

4. **Model Availability**:
   - Anime line model not released (risk assessment needed)
   - ControlNet 1.1 models in separate repo

## Performance Optimization

### Memory Management

**Low VRAM Mode** (`config.py`):
```python
save_memory = True  # Enables sliced attention + model shifting
```

**In Code**:
```python
if config.save_memory:
    model.low_vram_shift(is_diffusing=False)  # Move to CPU
    # ... prepare inputs ...
    model.low_vram_shift(is_diffusing=True)   # Move to GPU
```

### Training Optimization

**For Limited GPU Memory**:
```python
batch_size = 1
trainer = pl.Trainer(
    gpus=1,
    precision=32,
    callbacks=[logger],
    accumulate_grad_batches=4  # 4x gradient accumulation (4x slower)
)
```

**Recommended Settings**:
- Batch size: 4-8 (if GPU allows)
- Logic batch size: 64-128 via accumulation
- Learning rate: 1e-5 (2e-6 if sd_locked=False)
- Steps to converge: 3k-7k typically

### Inference Optimization

**Control Strength Scaling** (Guess Mode):
```python
# Magic number: 0.825^12 < 0.01 but 0.826^12 > 0.01
model.control_scales = [strength * (0.825 ** float(12 - i)) for i in range(13)]
```

**Standard Mode**:
```python
model.control_scales = [strength] * 13
```

## Key Files Reference

### Core Implementation
- `cldm/cldm.py:22` - ControlledUnetModel class
- `cldm/cldm.py:48` - ControlNet class
- `cldm/cldm.py:308` - ControlLDM wrapper
- `cldm/ddim_hacked.py` - Modified DDIM sampler
- `cldm/logger.py` - Training image logger

### Configuration
- `config.py:1` - Global save_memory flag
- `share.py:1` - Initialization (verbosity, sliced attention)
- `models/cldm_v15.yaml` - SD1.5 + ControlNet config
- `models/cldm_v21.yaml` - SD2.1 + ControlNet config

### Training
- `tutorial_train.py:1` - SD1.5 training script
- `tutorial_train_sd21.py:1` - SD2.1 training script
- `tutorial_dataset.py:1` - Dataset loader example
- `tutorial_dataset_test.py:1` - Dataset testing script

### Tools
- `tool_add_control.py:1` - Initialize ControlNet for SD1.5
- `tool_add_control_sd21.py:1` - Initialize ControlNet for SD2.1
- `tool_transfer_control.py:1` - Transfer to community models

### Gradio Demos
- `gradio_canny2image.py:1` - Canny edge demo
- `gradio_depth2image.py:1` - Depth control demo
- `gradio_hed2image.py:1` - HED boundary demo
- `gradio_pose2image.py:1` - Human pose demo
- `gradio_scribble2image.py:1` - Scribble control demo
- `gradio_seg2image.py:1` - Segmentation demo
- And 3 more variants...

## Research Insights

### Why Deep Encoder?

See [Ablation Study](https://github.com/lllyasviel/ControlNet/discussions/188):
- Deep encoder (reusing SD encoder) is critical for diverse controls
- Lighter alternatives (MLP, shallow nets) underperform
- SD encoder is a "deep, strong, robust, powerful backbone"
- Validated by other research: [ODISE](https://jerryxu.net/ODISE/), [VPD](https://vpd.ivg-research.xyz/)

### Precomputed ControlNet

See [Discussion](https://github.com/lllyasviel/ControlNet/discussions/216):
- Can speed up by 45% by precomputing control signals
- Trade-off: Less flexibility in real-time control strength adjustment
- Question: "Is it necessary?" given the trade-offs

### Sudden Converge Phenomenon

**Observation**: Model "suddenly" fits conditions at 3k-7k steps due to zero convolutions

**Implication**: Better to optimize batch size than extend training
- 3k steps with 100× batch > 100k steps with 1× batch
- Focus on quality of convergence, not post-converge duration
- Balance pre/post-converge training for best results

## Related Projects & Integrations

### Official Integrations
- [A1111 WebUI Plugin](https://github.com/Mikubill/sd-webui-controlnet) - Most popular integration
- [ControlNet-for-Diffusers](https://github.com/haofanwang/ControlNet-for-Diffusers) - HuggingFace Diffusers
- [HuggingFace Space](https://huggingface.co/spaces/hysts/ControlNet) - Online demo
- [Colab Notebooks](https://github.com/camenduru/controlnet-colab) - 65+ model demos

### Related Research
- [Composer](https://github.com/damo-vilab/composer) - Larger model, composable conditions
- [T2I-Adapter](https://github.com/TencentARC/T2I-Adapter) - Smaller, lighter alternative
- [ControlLoRA](https://github.com/HighCWu/ControlLoRA) - LoRA-based implementation
- [InstructPix2Pix](https://www.timothybrooks.com/instruct-pix2pix) - Instruction-based editing
- [Pix2Pix-Zero](https://github.com/pix2pixzero/pix2pix-zero) - Zero-shot translation

## Troubleshooting

### Out of Memory Errors

1. Enable low VRAM mode: `config.py` → `save_memory = True`
2. Reduce batch size: `batch_size = 1`
3. Use gradient accumulation instead
4. Use only_mid_control for training
5. Consider xformers (not included by default)

### Model Not Converging

1. Check "sudden converge" hasn't happened yet (wait until 7k steps)
2. Verify dataset normalization (jpg: [-1,1], hint: [0,1])
3. Ensure control images match expected format (RGB vs BGR, edge color)
4. Try increasing batch size via gradient accumulation
5. Check learning rate (1e-5 is standard)

### Gradio UI Issues

1. Canvas too small: Known Gradio limitation, no easy fix
2. Interactive drawing broken: Use external tool + upload workflow
3. Performance slow: Use low VRAM mode, reduce num_samples

### Detection/Annotation Issues

1. **Canny**: Check edge color (black/white background matters)
2. **HED**: Same edge color consideration
3. **MLSD**: Verify line color consistency
4. **Normal**: Check RGB vs BGR format
5. **Pose**: Hand detection is disabled in production models
6. **Segmentation**: Verify RGB vs BGR in segmentation maps

## Version Information

### Current Status
- **Version**: ControlNet 1.0 (stable)
- **Branch**: main (development on `claude/add-project-documentation-*`)
- **License**: Apache License 2.0

### ControlNet 1.1
- **Status**: Released in [separate nightly repo](https://github.com/lllyasviel/ControlNet-v1-1-nightly)
- **Integration**: Pending validation before merge to main repo
- **Release Date**: Announced 2023/02/14 in README

### Recent Updates (from git log)
- `ed85cd1` - README updates
- `d3284fc` - Change requested by anonymous user
- `33575b4` - License file additions
- `a948469` - ControlNetHED with Apache License 2.0
- `2d12a1b` - Bug fix for DDIM inversion

## Citation

If using this code or models in research:

```bibtex
@misc{zhang2023adding,
  title={Adding Conditional Control to Text-to-Image Diffusion Models},
  author={Lvmin Zhang and Anyi Rao and Maneesh Agrawala},
  booktitle={IEEE International Conference on Computer Vision (ICCV)},
  year={2023},
}
```

**Paper**: [arXiv:2302.05543](https://arxiv.org/abs/2302.05543)
**Supplementary**: [PDF Link](https://lllyasviel.github.io/misc/202309/cnet_supp.pdf)

## Contributing

This is a research project with active development. Key areas for contribution:
1. Memory optimization for 8GB GPUs
2. Batch annotation processing scripts
3. Improved UI/UX for interactive tools
4. Additional control modalities
5. Documentation improvements

## Support & Community

- **GitHub Issues**: Report bugs and request features
- **Discussions**: Share results, ask questions
- **HuggingFace**: Models and datasets
- **Community Plugins**: A1111 WebUI, ComfyUI, etc.

---

**Last Updated**: 2025-11-16
**Maintained By**: Original authors + community contributors
**Status**: Production-ready for research and creative applications

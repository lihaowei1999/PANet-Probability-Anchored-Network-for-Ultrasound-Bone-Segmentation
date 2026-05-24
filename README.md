# PANet: Probability-Anchored Network for Ultrasound Bone Segmentation

This reference describes the self-contained `PANet.py` implementation of the camera-ready paper **PANet: Probability-Anchored Network for Ultrasound Bone Segmentation** for MICCAI 2026.

PANet introduces a `K`-channel probability space between CNN features and segmentation logits. The network co-updates image features and probability maps through local probability exchange, feature-driven probability bias, and late-stage global probability reasoning.

## Architecture Figure

![PANet architecture overview](./SystemDesign.png)

The figure summarizes the paper network: a U-Net-like feature pathway is coupled with a probability space initialized by Gaussian anchors. PEM and PBM update probability maps from CNN features, PRM performs late-stage probability reasoning at `28 x 28` and `14 x 14`, and the shared UPE-Head produces intermediate and final segmentation logits.

## Main API

```python
from PANet import PANet, PANetConfig

config = PANetConfig(
    K=64,
    baseChannel=64,
    encRepeat=[2, 3, 4, 5],
    encSARepeat=[2, 3],
    decRepeat=[2, 2, 2],
)

model = PANet(config)
```

## Default Paper Configuration

| Field | Value | Meaning |
|---|---:|---|
| `K` | `64` | Probability-space channel count. Must be a perfect square. |
| `baseChannel` | `64` | Initial CNN feature width. |
| `encRepeat` | `[2, 3, 4, 5]` | Feature-probability co-update repeats at encoder stages `112`, `56`, `28`, `14`. |
| `encSARepeat` | `[2, 3]` | PRM repeats at `28` and `14` resolutions. |
| `decRepeat` | `[2, 2, 2]` | Feature-probability co-update repeats at decoder stages `28`, `56`, `112`. |

The paper uses encoder channels `64, 128, 256, 512, 512` in this implementation path, with probability dimension `K = 64` and PRM block size `2`.

## Core Paper Modules

### Gaussian Anchor Prior

Implementation: `GaussianAnchorPrior`

Initializes the probability logits from spatial Gaussian anchors arranged on a square grid. For `K=64`, the grid is `8 x 8`. This corresponds to the paper's probability-anchor initialization.

```python
A224 = model.anchorPrior(H, W, device).repeat(B, 1, 1, 1)
P224 = LogSoftmaxToProb(A224)
```

### Probability Exchange Module

Implementation: `ProbabilityExchangeModule`

Alias: `PEM`

Generates a spatially varying `3 x 3` local exchange kernel from CNN features. The kernel is used by `ProbabilitySpaceUpdateBlock` to redistribute local log-probability evidence.

```python
from PANet import PEM

pem = PEM(freeCh=128)
weights = pem(feature_map)  # (B, 9, H, W)
```

### Probability Bias Module

Implementation: `ProbabilityBiasModule`

Alias: `PBM`

Projects CNN features into the `K`-channel probability space as a feature-driven bias term.

```python
from PANet import PBM

pbm = PBM(freeCh=128, K=64)
bias = pbm(feature_map)  # (B, 64, H, W)
```

### Probability Space Update Block

Implementation: `ProbabilitySpaceUpdateBlock`

Combines PEM and optional PBM to update probability logits.

```python
block = ProbabilitySpaceUpdateBlock(freeCh=128, K=64, bias=False, enablePEM=True)
A_next = block(A, feature_map)
```

The implemented update keeps the same functional behavior as the original network: local exchange is enabled throughout encoder and decoder stages, while the current paper configuration instantiates co-update stages with `bias=False`.

### Feature-Probability Co-Update Stage

Implementation: `FeatureProbabilityCoUpdateStage`

Runs repeated pre-activation bottleneck CNN updates and probability-space updates.

```python
stage = FeatureProbabilityCoUpdateStage(
    freeInChannel=64,
    freeOutChannel=128,
    K=64,
    stride=2,
    repeat=2,
    bias=False,
    enablePEM=True,
)
feature_next, A_next = stage(feature, A)
```

### Probability Reasoning Module

Implementation: `ProbabilityReasoningModule`

Alias: `PRM`

Runs late-stage global self-attention in probability space. PRM aggregates probability vectors into `2 x 2` blocks, weights them with the UPE-Head confidence map, applies RoPE to query/key tokens, and broadcasts a bounded residual update back into log-probability space.

```python
from PANet import PRM

prm = PRM(K=64, embededDim=64, blockSize=2, numHeads=4)
A_next = prm(A, confidence_logits)
```

### Unified Probability Explanation Head

Implementation: `UnifiedProbabilityExplanationHead`

Alias: `UPEHead`

Decodes probability maps into segmentation logits at multiple resolutions. It is shared across intermediate predictions.

```python
from PANet import UPEHead

head = UPEHead(K=64)
seg_logits = head(probability_map)
```

## Forward Behavior

```python
x = torch.randn(1, 1, 224, 224)
model.train()
outputs = model(x)
```

During training, `model(x)` returns five logits:

| Output | Shape for `224 x 224` input | Source |
|---|---|---|
| `seg14` | `(B, 1, 14, 14)` | UPE-Head on `14 x 14` probability map |
| `seg28` | `(B, 1, 28, 28)` | UPE-Head on decoder `28 x 28` probability map |
| `seg56` | `(B, 1, 56, 56)` | UPE-Head on decoder `56 x 56` probability map |
| `seg112` | `(B, 1, 112, 112)` | UPE-Head on decoder `112 x 112` probability map |
| `finalSeg` | `(B, 1, 224, 224)` | final full-resolution segmentation head |

During evaluation or inference under `torch.no_grad()`, `model(x)` returns only `finalSeg`.

```python
model.eval()
with torch.no_grad():
    final_logits = model(x)
```

Inputs with one channel are repeated to three channels internally. Three-channel inputs are used directly.

## Multi-Level Training Loss

The paper supervises all predicted resolutions with binary segmentation loss. A typical training loss is:

```python
import torch.nn.functional as F


def dice_loss_with_logits(logits, target, eps=1e-6):
    prob = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (prob * target).sum(dim=dims)
    denom = prob.sum(dim=dims) + target.sum(dim=dims)
    dice = (2 * inter + eps) / (denom + eps)
    return 1 - dice.mean()


def panet_multilevel_loss(outputs, target):
    total = 0.0
    for logits in outputs:
        gt = F.interpolate(target, size=logits.shape[-2:], mode="nearest")
        bce = F.binary_cross_entropy_with_logits(logits, gt)
        dice = dice_loss_with_logits(logits, gt)
        total = total + bce + dice
    return total / len(outputs)
```

Expected target shape is `(B, 1, H, W)` with binary values.

## Minimal Training Step

```python
import torch
from PANet import PANet, PANetConfig

model = PANet(PANetConfig()).cuda()
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.0167,
    momentum=0.9,
    weight_decay=1e-4,
)

image = torch.randn(4, 1, 224, 224, device="cuda")
mask = torch.randint(0, 2, (4, 1, 224, 224), device="cuda").float()

model.train()
outputs = model(image)
loss = panet_multilevel_loss(outputs, mask)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

## Minimal Inference

```python
import torch
from PANet import PANet, PANetConfig

model = PANet(PANetConfig()).cuda().eval()
image = torch.randn(1, 1, 224, 224, device="cuda")

with torch.no_grad():
    logits = model(image)
    probability = torch.sigmoid(logits)
    prediction = probability > 0.5
```

## Checkpoint Compatibility

`PANet.load_state_dict` remaps the original implementation key prefix:

```text
.manifoldProbUpdateBlock. -> .probabilityUpdateBlock.
```

This allows checkpoints from the previous `ManifoldOnlySegNet` implementation to load into the paper-named `PANet` class.

```python
checkpoint = torch.load("old_manifold_only_segnet.pt", map_location="cpu")
model = PANet(PANetConfig())
model.load_state_dict(checkpoint, strict=True)
```

Backward-compatible aliases are also exposed:

```python
ManifoldOnlySegNetConfig = PANetConfig
ManifoldOnlySegNet = PANet
```

## Important Implementation Notes

- `K` must be a perfect square because Gaussian anchors are initialized on a square grid.
- PRM runs at the late encoder stages after the `28 x 28` and `14 x 14` co-update stages.
- The shared UPE-Head is used for intermediate predictions and for confidence guidance into PRM.
- The current `PANet.py` intentionally excludes `forwardD`, plotting code, and debug visualization paths.
- The file is self-contained and does not require the project configuration registry or external attention-block imports.

## Paper Module Name Mapping

| Paper term | Implementation name | Alias |
|---|---|---|
| Probability-Anchored Network | `PANet` | `ManifoldOnlySegNet` |
| PANet configuration | `PANetConfig` | `ManifoldOnlySegNetConfig` |
| Probability Exchange Module | `ProbabilityExchangeModule` | `PEM` |
| Probability Bias Module | `ProbabilityBiasModule` | `PBM` |
| Probability Reasoning Module | `ProbabilityReasoningModule` | `PRM` |
| Unified Probability Explanation Head | `UnifiedProbabilityExplanationHead` | `UPEHead` |
| Gaussian anchor initialization | `GaussianAnchorPrior` | none |
| Feature-probability co-update | `FeatureProbabilityCoUpdateStage` | none |

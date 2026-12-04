# Report draft: Step 2, convolutional autoencoder (Methods + Results skeleton)

> Michelle's section. Methods and Results are final (numbers from the Colab T4 runs of 2026-12-04).

## Methods

**Model.** We train a deterministic convolutional autoencoder from scratch in PyTorch. We use standard layers only: no pretrained weights and no ready-made autoencoder classes. The encoder has three convolutions with kernel 4, stride 2 and padding 1. Each one exactly halves the height and width (64 → 32 → 16 → 8) while the channels grow (32 → 64 → 128). Every convolution is followed by BatchNorm and LeakyReLU(0.2). The 8 × 8 × 128 = 8,192 features are flattened and mapped by a linear layer to the latent vector z ∈ ℝᵈ, with no activation, so the code keeps its sign for the latent analysis and the probes. The decoder mirrors the encoder: a linear layer back to 8,192 values with ReLU, a reshape to 128 × 8 × 8, two transposed convolutions (kernel 4, stride 2, padding 1) with BatchNorm and ReLU, and a final transposed convolution to 3 channels with a Sigmoid.

| Block | Output shape | Trainable parameters |
|---|---|---|
| Conv 3→32 (no bias) + BN | 32 × 32 × 32 | 1,536 + 64 |
| Conv 32→64 (no bias) + BN | 64 × 16 × 16 | 32,768 + 128 |
| Conv 64→128 (no bias) + BN | 128 × 8 × 8 | 131,072 + 256 |
| Flatten → Linear 8,192→d | d | 8,192d + d |
| Linear d→8,192 + ReLU, reshape | 128 × 8 × 8 | 8,192d + 8,192 |
| ConvT 128→64 (no bias) + BN | 64 × 16 × 16 | 131,072 + 128 |
| ConvT 64→32 (no bias) + BN | 32 × 32 × 32 | 32,768 + 64 |
| ConvT 32→3 + Sigmoid | 3 × 64 × 64 | 1,536 + 3 |
| **Total** | | **339,587 + 16,385d** (d = 32: 863,907; 64: 1,388,227; 128: 2,436,867) |

**Design choices.**
* *Dense AE vs. convolutional AE.* A dense AE with 1,024 / 256 hidden units would need about 25.7M parameters. Our conv AE needs 1.39M at d = 64, thanks to weight sharing and locality, which is the right prior for natural images.
* *Stride-2 convolutions vs. max-pooling.* Max-pooling throws away where each maximum was, which the decoder needs. A strided convolution learns its own downsampling.
* *Kernel 4 vs. kernel 3.* The course example design uses 3 × 3 kernels (about 1.24M parameters). We use 4 × 4 with stride 2 because the kernel is divisible by the stride. The transposed convolutions then overlap uniformly, which avoids checkerboard artifacts, and the size doubles exactly without `output_padding`.
* *Conv bias.* Convolutions followed by BatchNorm have no bias, because BatchNorm subtracts the mean and a bias would be cancelled out.
* *Data scaling.* Images are stored as uint8 and divided by 255, so inputs and targets are in [0, 1], which matches the Sigmoid output.

**Loss and training.** The reconstruction loss is the per-pixel mean squared error. That is the negative log-likelihood of a Gaussian decoder with fixed variance, up to constants. Averaging per pixel keeps the loss scale identical across runs. We train with Adam (learning rate 10⁻³, betas 0.9 / 0.999, no weight decay), batch size 128 (90 steps per epoch on 11,517 TRAIN images) and 30 epochs for every run, with seed 42. Shuffling and denoising noise use separate random generators, so the denoising run sees exactly the same batches in the same order as the default run. Runs resume from per-epoch checkpoints on Google Drive after a Colab disconnect. A unit test checks that a resumed run ends with bit-identical weights to an uninterrupted one.

**Controlled study.** Run 1 is the default (d = 64). Runs 2–4 each change exactly one setting: d = 32, d = 128, and denoising on. For denoising, the input is clamp(x + 𝒩(0, 0.1²), 0, 1) and the target is the clean x. Everything else, including the epoch budget, is identical. We wrote our predictions to `results/predictions.md` and committed them before Run 1.

**Measurements (VAL).** For every run we report the following, all at the final epoch:
* the reconstruction error as per-pixel MSE on clean VAL images ([0, 1] scale), the same metric for all runs, also given as PSNR;
* the training time, as wall-clock time for training plus VAL evaluation, summed over Colab sessions;
* the peak GPU memory (`torch.cuda.max_memory_allocated`, the maximum over sessions).

**Selection criterion.** For each run we freeze the encoder and fit a `StandardScaler` and a fixed logistic-regression probe (C = 1, L-BFGS, 1,000 iterations) on the TRAIN latents. We score macro-F1 on VAL. The run with the highest VAL macro-F1 becomes our autoencoder. If two runs are within 1 point, the one with the lower VAL MSE wins. We use macro-F1 because one class (milk can) has fewer images than the others. MSE alone would always favour the largest latent size, and the encoder is reused for latent analysis and classification. TEST is never used.

## Results

**Table 1.2: autoencoder settings (VAL, final epoch, Colab T4, 30 epochs each).**

| Run | Change | d | Params | VAL MSE | VAL PSNR (dB) | Probe VAL macro-F1 (%) | Train time (s) | Peak GPU (MB) | Chosen |
|---|---|---|---|---|---|---|---|---|---|
| 1 | default | 64 | 1,388,227 | 0.01530 | 18.15 | 45.35 | 51.7 | 563.6 | |
| 2 | latent size 32 | 32 | 863,907 | 0.01930 | 17.14 | 44.56 | 53.3 | 555.2 | |
| 3 | latent size 128 | 128 | 2,436,867 | **0.01172** | **19.31** | **46.88** | 55.8 | 580.2 | ✓ |
| 4 | denoising (σ = 0.1) | 64 | 1,388,227 | 0.01533 | 18.15 | 45.69 | 55.3 | 569.3 | |

**Reconstruction error.** VAL MSE fell steadily as the bottleneck widened: from 0.01930 at d = 32 to 0.01530 at d = 64 (−20.8%) and 0.01172 at d = 128 (−23.4%). The first drop landed at the low end of our predicted 20–35%. The second drop was larger than the 10–18% we predicted. In absolute terms the two steps were similar (−0.0040 and −0.0036), so we saw almost **no diminishing returns** up to d = 128. Our 64 × 64 images still hold a lot of detail that a 96:1 bottleneck can use. Fig. 2 shows that all four runs have flattened out by about epoch 20, so the gaps are not caused by under-training at a fixed budget.

**Denoising.** Run 4's clean-VAL MSE (0.01533) is within 0.2% of Run 1's (0.01530). That matches our "within ~10%" prediction, although the cost turned out even smaller than the 2–8% we expected. Its probe macro-F1 rose by only +0.34 points (45.69 vs 45.35), far short of the +1.5 to +3.0 we predicted. At σ = 0.1 the corruption seems too mild to change what the code captures. A stronger σ or masking noise would be the next thing to test.

**Cost.** Peak GPU memory stayed between 555 and 580 MB, a spread of 4.5%, as predicted (< 5%). Memory is driven by the batch activations, not by the 0.9–2.4M parameters. Training took 52–56 s per run. That 8% spread is above our < 5% prediction, but the absolute gap is only 4 s, so it is close to timing noise on a shared Colab GPU. Run 4's noise added about 7% over Run 1, not < 3%.

**Rebuilds (Fig. 3).** Every run recovers the global colour layout and the main silhouette of each class: the blue peacock body, the red fire engine, the white milk cans, the sky and steam of the geyser. Every run blurs texture (turtle shell, fur, foliage), as expected from an MSE loss that predicts the conditional mean. d = 128 is visibly the sharpest, with readable peacock and fire-engine edges, and d = 32 is the blurriest. In flat regions such as the snowplow sky, a faint regular grid is visible. This is mild transposed-convolution texture. Upsample + convolution is the alternative if it ever matters.

**Choice.** Under our pre-registered criterion we choose **Run 3 (d = 128)**. It has the highest probe VAL macro-F1, 46.88%, which is 1.19 points above the next run (Run 4). That is outside the 1-point tie margin, so the MSE tie-break was not needed. It also has the lowest VAL MSE, so both measures agree. The cost is 1.75× the parameters of the default for +1.5 macro-F1 points, while time and memory barely changed. Its checkpoint is `checkpoints/run3_latent128/last_ckpt.pt`, SHA-256 `87421f17…0177` (full hash in `results/checkpoints.csv`). Steps 3 and 4 use this encoder.

**Predictions vs results.**

| Prediction | Result | Verdict |
|---|---|---|
| MSE falls with d (128 < 64 < 32) | 0.0117 < 0.0153 < 0.0193 | ✓ |
| d 32 → 64 lowers MSE by 20–35% | −20.8% | ✓ |
| d 64 → 128 gives a smaller drop (10–18%) | −23.4% (no diminishing returns) | ✗ |
| Run 4 clean MSE within ~10% of Run 1 (2–8% higher) | +0.2% | ✓ (smaller than expected) |
| Run 4 probe +1.5 to +3.0 macro-F1 | +0.34 | ✗ |
| Peak memory spread < 5% | 4.5% | ✓ |
| Time spread across d < 5%; denoising overhead < 3% | 8% (4 s); 7% | ✗ (small in absolute terms) |

## AI-tool disclosure (Step 2)

Claude (Anthropic) was used as a tutor for the autoencoder theory and design, and it wrote the Step 2 code: `src/models/autoencoder.py`, `src/train_ae.py`, `src/analyze_ae.py`, `tests/test_autoencoder.py`, the Colab notebook and the architecture figure. Claude also drafted this section. Michelle checked the design choices and shape and parameter derivations by hand, wrote the predictions, ran all experiments on Colab, and checked the results against the run logs.

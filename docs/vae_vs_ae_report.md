# Autoencoder vs. Variational Autoencoder on 64×64 ImageNet-10: A Complete Mathematical & Empirical Comparison

**Team T05 — CSE473 Computational Intelligence (Milestone 1)**  
**Branch:** `khalifa/vae-comparison`  
**Author:** Abdulrhman Khalifa (building on Abdullah Fouad's Step 1 dataset, Youssef Michael's Step 2 ConvAE, Amr Sakr's Step 4A classifiers, and Ali Habib's Step 4B baselines & error analysis)

---

## Executive Summary

We re-implemented the entire CSE473 Milestone 1 pipeline using a **Convolutional $\beta$-Variational Autoencoder (`ConvVAE`)** with strict architectural, dataset, and evaluation parity against Team T05's **Deterministic Convolutional Autoencoder (`ConvAE`)** on our 10-class $64 \times 64$ RGB ImageNet subset (`11,517` TRAIN, `1,280` VAL, `500` TEST).

Three headline discoveries emerge from our controlled experiments:

1. **The Rate–Distortion–Semantics Trade-off (Information Bottleneck):** As $\beta$ increases from $0$ (AE) $\to 0.25 \to 1.0 \to 4.0$ at $d=128$, VAL reconstruction fidelity drops monotonically ($19.31 \to 19.12 \to 18.17 \to 16.60\text{ dB}$ PSNR) and KL rate shrinks ($\infty \to 169.3 \to 70.2 \to 23.4\text{ nats}$), **yet frozen linear-probe VAL Macro-F1 rises monotonically ($46.88\% \to 49.34\% \to 50.74\% \to 51.69\%$)**. Stronger KL regularization prunes high-frequency pixel noise and concentrates class-relevant global structure.
2. **Downstream Transfer Advantage:** Under identical `1,215,818`-parameter classifier parity, the winning $\beta=4.0$ VAE significantly outperforms AE on **frozen representations** (**53.27%** vs. **48.16%** TEST Macro-F1 for Linear Probe; **61.30%** vs. **54.20%** for MLP Probe; and **+11.4%** at 10% labels for Frozen Linear), while **fine-tuning** converges to parity (**76.78%** vs. **76.68%** TEST Macro-F1).
3. **Generative Geometry & Prior Holes (Slides 23 & 28):** Sampling $z \sim \mathcal{N}(0, I_{128})$ from AE produces uniform green artifacts (nearest VAL distance `42.2` vs. AE's `||z|| = 107.4` shell), whereas VAE samples lie near real data (`10.9`). On straight-line LERP, AE suffers severe midpoint edge-sharpness collapse (`0.74`–`0.86×`) across empty interior holes, whereas VAE preserves or exceeds endpoint sharpness (`0.88`–`1.11×`).

---

## 1. Architectural & Mathematical Foundations

![Architectural & Mathematical Comparison](../results/figures/cmp_fig01_architecture_math.png)

### 1.1 Deterministic Autoencoder (ERM & Rotational Invariance)
Given $x \in [0, 1]^{3 \times 64 \times 64}$ ($D = 12{,}288$), `ConvAE` learns $z = E_\phi(x) \in \mathbb{R}^d$ and $\hat{x} = D_\theta(z)$ by minimizing empirical per-pixel MSE:
$$\mathcal{L}_{\text{AE}}(\phi, \theta) = \frac{1}{N D} \sum_{i=1}^{N} \| x_i - D_\theta(E_\phi(x_i)) \|_2^2$$
Because $\mathcal{L}_{\text{AE}}$ places **no prior or structural constraint** on $z$, any invertible orthogonal rotation $R \in O(d)$ absorbed into $E_\phi$ and $D_\theta$ leaves $\mathcal{L}_{\text{AE}}$ unchanged. Consequently, AE latent coordinates are unbounded ($\|z\|_2 = 107.4 \pm 21.0$) and unaligned with semantic factors.

### 1.2 Variational Autoencoder (ELBO, Closed-Form KL & Reparameterization)
A VAE posits a generative model $p_\theta(x, z) = p(z) p_\theta(x \mid z)$ with $p(z) = \mathcal{N}(0, I_d)$ and amortized diagonal Gaussian posterior $q_\phi(z \mid x) = \mathcal{N}(\mu_\phi(x), \operatorname{diag}(\sigma_\phi^2(x)))$. Maximizing $\log p_\theta(x)$ via Jensen's inequality yields the $\beta$-ELBO objective:
$$\mathcal{L}_{\beta\text{-VAE}}(\phi, \theta; x) = \underbrace{\mathbb{E}_{q_\phi(z \mid x)}\!\left[\|x - D_\theta(z)\|_2^2\right]}_{\text{Distortion (per-image SSE)}} + \beta \cdot \underbrace{D_{\mathrm{KL}}\!\left(q_\phi(z \mid x) \,\|\, \mathcal{N}(0, I_d)\right)}_{\text{Rate (nats / image)}}$$
For diagonal Gaussians, the KL term has an exact closed form:
$$D_{\mathrm{KL}}(q_\phi(z \mid x) \,\|\, p(z)) = -\frac{1}{2} \sum_{j=1}^{d} \left(1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2\right)$$
To backpropagate through stochastic sampling $z \sim q_\phi(z \mid x)$, we use the **reparameterization trick**:
$$z = \mu_\phi(x) + \sigma_\phi(x) \odot \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I_d)$$
moving all randomness into parameter-free $\varepsilon$ so pathwise gradients $\nabla_\phi z$ flow cleanly into both `fc_mu` and `fc_logvar`.

---

## 2. Step 2: Controlled 5-Run Study & Rate–Distortion–Semantics

![Training Dynamics & Rate-Distortion](../results/figures/cmp_fig02_training_and_rate_distortion.png)

| Model / Run | $d$ | $\beta$ / $\sigma$ | Params | VAL MSE | VAL PSNR (dB) | VAL KL (nats) | Active Units | Probe VAL Macro-F1 (%) |
|---|---|---|---|---|---|---|---|---|
| `run3_latent128` (AE Winner) | 128 | $\beta=0$ | 2,436,867 | **0.011718** | **19.31** | $\infty$ | 128/128 | 46.88 |
| `vae_run1_default` | 64 | $\beta=1.0$ | 1,912,579 | 0.016061 | 17.94 | 65.3 | 64/64 | 46.23 |
| `vae_run2_latent32` | 32 | $\beta=1.0$ | 1,126,083 | 0.019526 | 17.09 | 48.5 | 32/32 | 44.20 |
| `vae_run3_latent128` | 128 | $\beta=1.0$ | 3,485,571 | 0.015248 | 18.17 | 70.2 | 128/128 | 50.74 |
| `vae_run4_beta025` | 128 | $\beta=0.25$ | 3,485,571 | 0.012248 | 19.12 | 169.3 | 128/128 | 49.34 |
| **`vae_run5_beta4` (VAE Winner)** | **128** | **$\beta=4.0$** | **3,485,571** | **0.021871** | **16.60** | **23.4** | **116/128** | **51.69** |

![Reconstructions & Error Maps](../results/figures/cmp_fig03_reconstructions_and_error_maps.png)

---

## 3. Step 3: Latent Geometry, Projections, Traversals & Prior Generation

### 3.1 Norm Shells, KL Pruning & Gaussianity
![Latent Geometry & Gaussianity](../results/figures/cmp_fig04_latent_geometry_and_gaussianity.png)

- **Norm Shell:** AE latents sit at $\|z\|_2 = 107.4 \pm 21.0$, whereas VAE $\beta=4.0$ posterior means contract to $\|z\|_2 = 4.6 \pm 1.2$ (inside the $\sqrt{d}=11.31$ prior shell, with $12/128$ dimensions pruned to $\mathrm{KL}_j \approx 0$).
- **2D Projections & 128-D Overlap:**

![UMAP & t-SNE Projections](../results/figures/cmp_fig05_latent_maps_umap_tsne.png)
![128-D Class Overlap Heatmaps](../results/figures/cmp_fig06_class_overlap_heatmaps.png)

### 3.2 Traversals & Interpolations (Empty Interior Holes)
![Latent Traversals & Sensitivity](../results/figures/cmp_fig07_traversals_disentanglement.png)
![Interpolations & Empty Holes](../results/figures/cmp_fig08_interpolations_and_holes.png)

### 3.3 Unconditional Prior Generation ($z \sim \mathcal{N}(0, I_{128})$)
![Prior Generation Showdown](../results/figures/cmp_fig09_prior_generation.png)

---

## 4. Step 4: Downstream Classification & Label Efficiency (Exact Parity)

Using `VAEFeatureEncoder` (`1,215,818` params at $d=128$, identical to `ConvEncoder + LinearProbe`), we ran the exact same 18 hyperparameter trials + 10% 3-seed protocol as Amr Sakr & Ali Habib:

| Classifier | AE 100% TEST F1 (%) | VAE 100% TEST F1 (%) | AE 10% TEST F1 (%) | VAE 10% TEST F1 (%) |
|---|---|---|---|---|
| **1a. Frozen Linear** | 48.16 | **53.27** (+5.11) | 38.50 ± 1.35 | **49.90 ± 0.14** (+11.40) |
| **1b. Frozen MLP** | 54.20 | **61.30** (+7.10) | — | — |
| **2. Fine-Tuned Encoder** | 76.68 | **76.78** (+0.10) | **58.94 ± 0.29** | 58.85 ± 1.24 (TIE) |
| **3. Supervised Baseline** | 77.31 | *(shared)* | 59.90 ± 1.36 | *(shared)* |
| **4. Pretrained ResNet-18** | 96.61 | *(shared ceiling)* | — | — |

![Step 4 Classifiers & Confusion Delta](../results/figures/cmp_fig10_classifiers_and_confusion.png)

---

## 5. Practical Conclusions
1. **Use $\beta$-VAE when frozen representations, linear separability, or generative sampling matter:** $\beta=4.0$ beats AE by **+5.11%** (Frozen Linear 100%), **+7.10%** (Frozen MLP 100%), and **+11.40%** (Frozen Linear 10%).
2. **Use AE when pixel-level reconstruction fidelity (PSNR) is the primary goal:** AE achieves `19.31 dB` vs. `16.60 dB` for $\beta=4.0$ VAE.
3. **End-to-end fine-tuning equalizes both:** With 100% labels, Fine-Tuned AE (`76.68%`) and Fine-Tuned VAE (`76.78%`) converge to statistical parity.

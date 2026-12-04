# Report draft: Step 3, Latent Space Analysis & Interpretability (Methods + Results)

> Khalifa's section. All measurements are from the frozen winning Step 2 autoencoder (`run3_latent128`, d = 128) evaluated strictly on the VAL split (N = 1,280). TEST is never loaded or inspected.

## Methods

**Model and split discipline.** We analyze the frozen winning autoencoder from Step 2, `run3_latent128` (`ConvAutoencoder` with channels `(32, 64, 128)`, latent dimension `d = 128`, 2,436,867 parameters; checkpoint `checkpoints/run3_latent128/last_ckpt.pt`, SHA-256 `87421f17259b02d941f54bd0238685efd3a3bde0e340aae2e84e977f40705177`). All 1,280 validation images (`val_images`, `val_labels`) are loaded from `dataset_64x64.npz` (SHA-256 `00f59c6191e2a799df8da5a2955e9c25938e541a543d1578c6ee4967e003904a`) and scaled to `[0, 1]` by dividing `uint8` pixels by 255.0, matching the autoencoder's Sigmoid output range without dataset mean/std normalization. We run the model in `.eval()` mode inside `torch.no_grad()` so BatchNorm layers use their frozen running statistics. Recomputed clean VAL MSE is `0.011718` (`PSNR = 19.31 dB`), matching Step 2's logged `0.0117179` (`19.31 dB`) identically.

**Unsupervised 2D latent mapping.** We project the `1280 × 128` VAL latent matrix `Z` to 2D using three complementary unsupervised methods:
1. **PCA (linear baseline):** captures global linear variance (`21.78%` total across PC1 and PC2).
2. **t-SNE (`perplexity = 30`, PCA-50 pre-reduction, `init = "pca"`, `max_iter = 1000`, `seed = 42`):** preserves local neighborhood probabilities using Student-t heavy tails to mitigate crowding.
3. **UMAP (`n_neighbors = 15`, `min_dist = 0.1`, Euclidean metric, `seed = 42`):** balances local neighborhood graphs with slightly better preservation of inter-cluster layout than t-SNE.

Class labels are used *only* to color points and locate class centroids after projection—never during fitting. Because 2D nonlinear projections distort cluster sizes and inter-cluster distances, all quantitative class-overlap metrics (leave-one-out `k`-NN neighborhood confusion matrix at `k = 10`, 1-NN purity, centroid distances, and Silhouette scores) are computed directly in the full **128-D latent space**.

**Variance-ranked latent traversals.** For an unregularized deterministic autoencoder, each latent coordinate has its own learned scale (`σ ∈ [6.59, 19.81]` here). Sweeping a raw `[-3, +3]` numeric range would perturb high-variance dimensions such as `z[117]` (`σ = 19.81`) by only `±0.15σ`, producing barely visible pixel changes. Instead, we rank all 128 coordinates by VAL variance and sweep the top 6 active dimensions across `α ∈ [-3, +3]` standard deviations (`z_mod[k] = z_base[k] + α · σ_k`, 9 steps) around the global VAL medoid (`#42`, `box turtle`), holding the other 127 coordinates fixed so `α = 0` reproduces the exact base reconstruction. To verify that observed effects are not specific to one image, we also measure endpoint RMSE and `ΔRGB / ΔLuminance` between `-3σ` and `+3σ` averaged over a fixed 64-image VAL probe set.

**Linear latent interpolations.** Across 4 diverse class pairs (most overlapping pair, two visually contrasting pairs, and the most distant centroid pair), we interpolate between class medoids via `z(t) = (1 - t) z_A + t z_B` for 9 evenly spaced steps `t ∈ [0, 1]` and decode every point (`Fig. 4d`). We compare LERP against spherical linear interpolation (SLERP) and measure two midpoint (`t = 0.5`) diagnostics: relative norm contraction `||z(0.5)|| / (0.5(||z_A|| + ||z_B||))` and relative spatial gradient sharpness (mean finite-difference edge magnitude at `t = 0.5` divided by endpoint reconstructions).

---

## Results & Interpretation

### 1. Latent Space Geometry
All 128 coordinates remain active on VAL (`σ_min = 6.59`, `σ_median = 7.94`, `σ_max = 19.81`; zero near-dead dimensions below `0.05 × σ_median`). Latent codes have L2 norm `107.37 ± 20.95` (range `40.55–182.27`). Spectral analysis reveals strong low-rank redundancy: the PCA participation ratio (effective dimensionality) is **25.42** out of 128, with the top 10, 32, and 64 principal components explaining `47.4%`, `69.7%`, and `85.5%` of total latent variance respectively (`PC1 = 14.25%`, `PC2 = 7.53%`).

### 2. 2D Latent Map & Overlapping Classes (Fig. 4a, Fig. 4b)
In `Fig. 4a`, both t-SNE and UMAP show broad mixing across classes, with only `9: geyser` (cyan, right flank) and parts of `7: snowplow` / `8: toilet seat` forming partially distinct lobes. Quantitative 128-D metrics confirm this weak unsupervised separation: overall `10-NN` purity is **22.3%** (`1-NN` purity **26.2%**) and overall Silhouette score is **−0.0426** (compare against `46.88%` macro-F1 when a supervised linear probe learns class-discriminative projections in Step 2). Pixel-wise MSE forces the autoencoder to allocate most of its 25.4 effective dimensions to global color, brightness, and background layout rather than fine semantic identity.

Classes with distinctive scene palettes cluster best in 128-D (`geyser`: `41.8%` 10-NN purity, Silhouette `+0.041`; `box turtle`: `36.9%`, `+0.040`; `toilet seat`: `33.2%`), while animals embedded in varied outdoor backgrounds (`Leonberg`: `9.5%`; `Newfoundland`: `11.4%`; `howler monkey`: `15.3%`) or cluttered scenes (`milk can`: `9.9%`; `fire engine`: `11.3%`) scatter widely. The top overlapping pairs in `Fig. 4b` are:

1. **`box turtle ↔ peacock` (symmetric 10-NN overlap `22.0%`, centroid distance `19.93`, cosine similarity `0.949`):** Closest cross-class pairs such as `#42 ↔ #176` (`d = 50.2`), `#68 ↔ #159` (`d = 53.4`), and `#12 ↔ #180` (`d = 58.3`) pair centered textured animals surrounded by dense, mottled grey/brown/green backgrounds (asphalt/leaf litter vs. muted fan feathers and foliage).
2. **`box turtle ↔ Leonberg` (symmetric 10-NN overlap `19.7%`, centroid distance `16.11`, cosine similarity `0.968`):** `34.5%` of Leonberg's 10 nearest neighbors belong to `box turtle`. Closest pairs `#42 ↔ #321` (`d = 55.1`) and `#121 ↔ #384` (`d = 58.0`) share warm tan/brown foreground objects resting on low-contrast grey, sandy, or grassy floors.
3. **`box turtle ↔ howler monkey` (symmetric 10-NN overlap `15.8%`, centroid distance `22.73`, cosine similarity `0.934`):** `26.9%` of howler monkey neighbors are box turtles; pairs `#42 ↔ #598` (`d = 58.6`) and `#68 ↔ #644` (`d = 59.5`) share compact dark silhouettes framed by cluttered green/brown foliage.

A secondary structural overlap appears in the `10-NN` matrix between **`milk can` and `toilet seat`** (`22%` of milk can's neighbors are toilet seats), driven by bright white/metallic cylindrical shapes against indoor walls. Conversely, **`Newfoundland ↔ geyser`** has the widest centroid separation (`61.01`, cosine `0.541`), contrasting dark fur on green grass against bright white vertical steam and sky.

### 3. Latent Traversals & Entanglement (Fig. 4c)
Sweeping each of the top 6 variance-ranked coordinates from `−3σ` to `+3σ` (`Fig. 4c`) exposes **heavily entangled representations** dominated by global tone and coarse contrast rather than isolated semantic attributes:

| Rank | Dim | VAL σ | 64-Img RMSE | 64-Img ΔRGB (R, G, B) | 64-Img ΔLum | Dominant Visual Effect Observed in Fig. 4c |
|---|---|---|---|---|---|---|
| 1 | `z[117]` | 19.81 | 0.2583 | (−0.194, −0.232, −0.184) | −0.215 | Global brightness & contrast: shifts bright beige-green scene (`−3σ`) to dark slate while thickening/darkening the central foreground blob (`+3σ`) |
| 2 | `z[42]` | 12.29 | 0.1369 | (−0.032, −0.074, −0.101) | −0.065 | Cool-to-warm contrast: suppresses blue/green channels and shifts cool grey-blue backdrop toward warm dark brown |
| 3 | `z[80]` | 11.06 | 0.1194 | (+0.025, +0.069, +0.069) | +0.056 | Warm-dark to cool-bright shift: boosts green/blue background luminance and softens foreground edge contrast |
| 4 | `z[103]` | 10.68 | 0.1263 | (+0.003, −0.014, +0.044) | −0.002 | Isoluminant hue & shadow shift: nearly zero net brightness change (`−0.002`) while shifting warm brown vs. cool blue-grey tint and horizontal shading |
| 5 | `z[100]` | 10.43 | 0.1221 | (+0.036, +0.030, +0.025) | +0.031 | Mild overall brightening (`+0.031` lum) paired with softening/spreading of the central dark silhouette |
| 6 | `z[44]` | 10.17 | 0.1089 | (−0.046, −0.055, −0.046) | −0.051 | Mild darkening (`−0.051` lum) and sharpening of the central foreground mass |

Every top coordinate couples background color, illumination, and foreground shape simultaneously. Because a deterministic AE minimizes only pixel reconstruction MSE with no independence or KL prior (unlike a β-VAE), the encoder spreads variance across arbitrary correlated directions in `ℝ¹²⁸`.

### 4. Class Interpolations & Deterministic AE vs. VAE Comparison (Fig. 4d)

| Cross-Class Medoid Pair | Selection Role | 128-D Dist | LERP Mid Norm (`t=0.5`) | LERP Mid Edge Ratio | SLERP Mid Edge Ratio | Nearest VAL Class at `t=0.5` |
|---|---|---|---|---|---|---|
| `box turtle (#42) → peacock (#176)` | Most overlapping | 50.22 | 0.945× | 0.793× | 0.839× | `box turtle` |
| `peacock (#176) → fire engine (#653)` | Contrasting color/shape | 68.03 | 0.908× | 0.737× | 0.811× | `fire engine` |
| `geyser (#1160) → box turtle (#42)` | Scene vs. object | 69.61 | 0.869× | 0.803× | 0.913× | `toilet seat` |
| `Newfoundland (#435) → geyser (#1160)` | Most distant centroids | 106.16 | 0.774× | 0.741× | 0.966× | `toilet seat` |

Visually (`Fig. 4d`), intermediate reconstructions do not morph semantically from one object to another; instead, endpoint structures fade into washed-out, blurry grey-brown overlays around `t = 0.5` (`20–26%` drop in spatial edge gradient energy across all 4 pairs). On the most distant pair (`Newfoundland → geyser`), linear interpolation pulls `z(0.5)` inward by **22.6%** in L2 norm (`0.774×`) into a generic low-contrast region whose nearest real neighbor is an unrelated class (`toilet seat`), whereas constant-radius SLERP preserves `96.6%` of endpoint edge energy.

**Why deterministic AEs show latent holes vs. VAEs (Slide 23):**
- **Unregularized shell vs. Gaussian prior:** Our deterministic AE maps training images onto unregularized, non-convex regions in `ℝ¹²⁸` (`||z|| ≈ 107.4 ± 21.0`). Linear chords between distant class clusters cut across low-density interior "holes" that the decoder never saw during training, causing `D(z(0.5))` to collapse toward blurry average textures.
- **How a VAE resolves this:** A Variational Autoencoder optimizes the ELBO, adding `D_KL(q_φ(z|x) || 𝒩(0, I))` alongside reconstruction loss. That KL penalty packs posterior clouds into a smooth, overlapping, zero-centered unit Gaussian ball (`||z|| ≈ √d`) with zero empty pockets, ensuring interpolated and randomly sampled codes decode into coherent images—at the classic trade-off of slightly softer single-sample reconstructions compared to a deterministic AE.

---

## AI-tool disclosure (Step 3)
Antigravity (Google Deepmind coding assistant) was used to implement `src/analysis/latent_space.py`, `src/analysis/visualize.py`, `tests/test_latent_space.py`, `notebooks/step3_latent_viz.ipynb`, and draft this report section from the measured run outputs. Khalifa verified the mathematical protocol (VAL-only split isolation, variance-scaled traversals, 128-D vs. 2D overlap metrics, LERP/SLERP diagnostics, and AE vs. VAE interpretation), visually inspected all generated Figure 4 panels, and ran all unit tests and analysis scripts against the team's frozen dataset and Step 2 checkpoint.

# Technical Notes: D2NN Physical Feasibility Evaluator

## Physics Background

### Diffractive Deep Neural Networks (D2NN)

A D2NN (Lin et al. 2018) implements an artificial neural network entirely in the optical domain. Thin diffractive layers — each a spatially varying phase mask — replace learned weight matrices. Light from an input object propagates through successive layers via free-space diffraction; the final intensity pattern at a detector plane encodes the network output (e.g., digit classification by spatially segregated detector regions).

Training optimises the per-pixel phase values of each layer using backpropagation through a differentiable diffraction model. Inference is passive: the trained phase masks are fabricated (e.g., 3D printed or lithographically patterned) and the computation happens at the speed of light.

The key challenge this evaluator addresses: a set of phase masks that converges well in simulation may still be physically unrealizable due to sampling artifacts, energy budget failures, or fabrication tolerances.

### Angular Spectrum Method (ASM)

ASM is the scalar diffraction propagation method used throughout this implementation. For a monochromatic field `U(x,y)` at wavelength `lambda`, the field after propagating axial distance `z` is:

```
U_out(x,y) = IFFT[ FFT[U_in(x,y)] * H(fx,fy) ]

H(fx,fy) = exp(j * 2*pi*z * sqrt(1/lambda^2 - fx^2 - fy^2))
           for fx^2 + fy^2 < 1/lambda^2, else 0
```

where `(fx, fy)` are spatial frequencies. The transfer function `H` is evanescent (zero) beyond the optical band-limit `f_max = 1/lambda`.

The simulation grid imposes a maximum representable spatial frequency `f_nyq = 1/(2*dx)`. For ASM to be valid, the propagating angular spectrum must fit within the Nyquist zone, i.e., the field must not acquire spatial frequencies near `f_nyq` during propagation.

ASM is preferred over Fresnel approximation here because it remains valid for tight focusing and short propagation distances (no paraxial restriction beyond scalar wave optics).

### Phase Masks

Each diffractive layer applies a multiplicative complex transmittance:

```
t(x,y) = exp(j * phi(x,y))
```

where `phi(x,y)` in [0, 2*pi] is the learned phase pattern. This is a pure-phase element (amplitude = 1 everywhere), consistent with fabricated phase-only diffractive optical elements. The physical realisation is a surface-relief profile with height `h(x,y) = phi(x,y) * lambda / (2*pi*(n-1))` for refractive index `n`.

---

## Check 1: Sampling / ASM Band-limit

### What the Band-limit Means

When a field propagates, its angular spectrum shifts toward higher spatial frequencies (evanescent region) near sharp features or strongly diffracting edges. If this energy reaches the Nyquist frequency of the simulation grid, it aliases — wrapping around and corrupting the field.

The ASM transfer function masks all frequencies beyond `1/lambda`, but if the numerical grid does not adequately oversample the field, the physical band-limit and the numerical Nyquist limit can collide, causing spectral leakage.

### Edge Energy Ratio Criterion

The check computes the fraction of total field energy residing in a border strip around the simulation window (default: outermost 10% of pixels on each edge). This is the `edge_energy_ratio`.

```
edge_energy_ratio = sum(|U|^2 at border) / sum(|U|^2 total)
```

**Threshold: 0.20** (20%). If more than 20% of energy is at the window edge, significant aliasing is likely. The field is "hitting the wall" and would wrap around in a periodic-boundary FFT computation.

### Why It Matters

Aliased fields produce ghost foci, spurious intensity patterns at the detector, and incorrect phase gradients during training. A design that fails this check cannot be trusted — the simulation output does not correspond to the physical system.

---

## Check 2: Energy Conservation

### Padded FFT and Conservation

To reduce circular convolution artifacts in ASM propagation, the field is zero-padded before FFT (default padding factor: 8x, i.e., a 256-grid becomes 2048 before transform). After propagation and inverse FFT, only the central `N x N` region is retained.

Energy conservation is checked by comparing the total intensity integral before and after propagation:

```
rel_err = |sum(|U_out|^2) - sum(|U_in|^2)| / sum(|U_in|^2)
```

**Threshold: 2%** (`rel_err > 0.02` = FAIL). This is a tight bound; in a well-sampled simulation with adequate padding, ASM conserves energy to numerical precision.

### Capture Fraction

The `capture_fraction` is the fraction of output energy within the detector window relative to total energy in the padded simulation plane. A low capture fraction (e.g., 5%) means most of the light has diffracted outside the detector field of view — either the detector is too small, the propagation distance too long, or the beam is diverging excessively.

Note: capture fraction does not cause energy_ok to fail directly, but it feeds into the power/photon budget check.

---

## Check 3: Absolute Power / Photon Budget

### Power Trace

Starting from a specified source irradiance `I_source` (W/cm²) and input aperture area `A_input` (cm²):

```
P_source = I_source * A_input                      # total optical power at input
P_det    = P_source * capture_fraction * eta_opt   # power reaching detector
                                                   # (eta_opt: any bulk optical loss)
```

### Photon Count per Exposure

```
E_photon = h * c / lambda                          # energy per photon (J)
N_photons = (P_det * t_exp) / E_photon             # photons per exposure
N_electrons = N_photons * QE                       # photoelectrons
```

Where:
- `t_exp`: exposure time (seconds)
- `QE`: detector quantum efficiency (typically 0.5–0.9 for silicon at 530 nm)

A minimum threshold (e.g., 100 photoelectrons per detector pixel per exposure) is applied. Below this, shot noise dominates and classification is unreliable.

---

## Check 4: SNR Model

### Noise Sources

The SNR at each detector pixel follows:

```
SNR = S / sqrt(S + N_read^2 + N_dark * t_exp)
```

Where:
- `S` = signal electrons (from photon budget above)
- `N_read` = read noise RMS (electrons, e.g., 2–5 e- for scientific CMOS)
- `N_dark` = dark current (electrons/pixel/second, e.g., 0.01–1 e-/px/s)

Shot noise is `sqrt(S)` (Poisson statistics). The denominator is the total noise in electrons RMS.

A per-pixel SNR map is computed over the detector region. The minimum and mean SNR across active detector zones are reported. Typical usability threshold: SNR > 10 for classification; SNR > 3 is the detection floor.

---

## Check 5: Monte Carlo Tolerance Analysis

### Perturbation Model

N trials (default: 200) are run with independent random perturbations applied to the nominal design. Each trial applies a combination of:

| Perturbation | Description | Typical sigma |
|---|---|---|
| Layer lateral shift | Random (dx, dy) translation of each phase mask | 1–5 µm |
| Layer rotation | In-plane angular misalignment | 0.01–0.1 deg |
| Axial z-error | Defocus: layer separation deviated from nominal | 10–50 µm |
| Surface height noise | Per-pixel Gaussian height error on phase mask surface | lambda/20 |
| Phase screen | Additional random wavefront aberration (Kolmogorov or Gaussian) | sigma_phi rad |
| PRNU | Photo-response non-uniformity: pixel-to-pixel gain variation | 1–3% RMS |
| Crosstalk | Nearest-neighbour detector pixel leakage | 0.5–2% |

### Pass Rate

Each perturbed trial is evaluated for classification accuracy (or a proxy metric, e.g., correct detector zone peak). A trial "passes" if performance exceeds the tolerance threshold (configurable, e.g., 90% of nominal accuracy).

```
pass_rate = (number of passing trials) / N_trials
```

**Target: pass_rate >= 0.80** (80%). Designs below this are too sensitive to manufacturing variability. The Monte Carlo result identifies which perturbation type contributes most to failure, guiding tighter fabrication specs.

---

## Detector Mapping: Pixel Binning

### Simulation Grid to Physical Detector

The simulation pixel pitch `dx` (physical size per simulation pixel) does not generally equal the physical detector pixel pitch `p_det`. When mapping simulated intensity to detector pixels, a binning (averaging) operation is performed:

```
bin_factor = p_det / dx
```

This must ideally be a positive integer for clean binning. If `bin_factor` is non-integer, the code performs nearest-integer binning and issues a warning.

### Non-Integer Binning Warning

A non-integer bin factor introduces a systematic geometric distortion: each detector pixel does not map to an exact integer number of simulation cells. This creates ~`frac(bin_factor) / bin_factor` fractional aliasing. For example:

```
p_det = 3.45 µm,  dx = 1.5 µm  -->  bin_factor = 2.3
```

The fractional part is 0.3, which introduces approximately **25% systematic intensity error** in the detector mapping. This is flagged with a `WARNING: non-integer pixel binning` message and the estimated mapping error is included in the report.

Mitigation: choose `dx` to be a rational divisor of `p_det`, or resize the simulation grid.

---

## FFT Normalization Convention

### "ortho" Norm

NumPy's `np.fft.fft2` with `norm="ortho"` applies a `1/sqrt(N)` factor to both forward and inverse transforms, making FFT and IFFT symmetric. This preserves Parseval's theorem:

```
sum(|U|^2) == sum(|FFT(U)|^2)   [with ortho norm]
```

This is the convention used throughout this implementation for energy consistency checks. It means the ASM transfer function `H(fx,fy)` is applied directly to the ortho-normalised spectrum without additional scaling.

### Interaction with Band-limit Masking

When `H` zeros out evanescent frequencies (`fx^2 + fy^2 > 1/lambda^2`), energy is removed from the spectrum. This is physical — evanescent components decay exponentially and do not propagate. With ortho norm, this energy removal is directly measurable via Parseval and is correctly attributed to the evanescent cut rather than to numerical error.

---

## Known Issues in the Reference Design

The default parameter set (v02B notebook, reference geometry below) has three known physical failures. These are documented as reference cases to guide re-design, not bugs in the evaluator code.

### 1. sampling_ok = False

```
edge_energy_ratio = 0.41  (threshold: 0.20)
```

The simulated field spreads to the window boundary during the 20 mm final propagation. At `dx = 1.5 µm` over a `256 x 256` window, the physical window is only `384 µm x 384 µm`. A beam diffracting freely for 20 mm expands to a diameter far exceeding this. The edge energy ratio of 0.41 means 41% of energy is aliasing at the boundary.

Fix: increase `N` (grid size) or reduce propagation distances, or insert aperture stops to confine the beam.

### 2. energy_ok = False

```
capture_fraction ≈ 5%,  rel_err ≈ 42%
```

Only 5% of diffracted energy falls within the padded simulation window at the detector plane. The 42% relative error is consistent with a field that has largely diffracted beyond the simulated region. Even with 8x zero-padding (2048 grid), the beam has spread beyond the padded window.

Fix: Same as sampling fix. The energy check and sampling check share the same root cause — the window is too small for the propagation geometry.

### 3. Non-integer Pixel Binning (~25% Systematic Error)

```
detector pixel pitch: 3.45 µm  (Sony IMX174 / similar)
simulation dx:        1.50 µm
bin_factor:           2.3  (non-integer)
estimated mapping error: ~25%
```

This does not cause a hard FAIL but is flagged as a WARNING. The intensity recorded per detector pixel is not self-consistent with the simulation resolution.

Fix: set `dx = 1.725 µm` (bin_factor = 2.0) or `dx = 1.15 µm` (bin_factor = 3.0).

---

## Reference Geometry (Design Parameters)

| Parameter | Value | Notes |
|---|---|---|
| Grid size N | 256 x 256 | Simulation pixels per layer |
| Pixel pitch dx | 1.5 µm | Physical size per simulation pixel |
| Padding factor | 8x (2048) | Zero-pad for ASM propagation |
| Number of layers | 2 | Phase mask layers |
| Layer 1 position | z = 5 mm | From input plane |
| Layer 2 position | z = 10 mm | From input plane |
| Detector position | z = 30 mm | From input plane |
| Wavelength lambda | 530 nm | Green LED (narrowband) |
| Source type | LED (quasi-coherent) | Partial spatial coherence |
| Detector pixel pitch | 3.45 µm | Reference detector spec |

---

## Roadmap

- [ ] Fix sampling geometry: increase N to 512 or 1024, or reduce propagation distances to keep field within window
- [ ] Add aperture stop model: circular or rectangular hard aperture at each layer edge to limit beam spread
- [ ] Fix pixel binning: choose `dx` to be an integer divisor of detector pitch
- [ ] Extract `src/` package: move propagation, check functions, and SystemPackage writer out of notebook into importable modules
- [ ] Add training notebook: gradient-descent optimisation of phase masks with physics-consistent differentiable propagator
- [ ] Multi-wavelength support: extend to broadband LED (spectral averaging over coherence bandwidth)
- [ ] Fabrication export: generate layer phase maps as 8-bit PNG / STL height profiles for 3D printing pipeline
- [ ] Experimental validation section: compare simulated vs. measured far-field patterns for a fabricated test layer

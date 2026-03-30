# D2NN Physical Feasibility Evaluator

A physics-based validation system for Diffractive Deep Neural Network (D2NN) designs, determining whether a proposed optical architecture is physically realizable before committing to fabrication.

## What It Does

Given a D2NN design specification — layer geometry, illumination source, phase masks, and detector — the system runs five sequential physics checks and produces a machine-readable `SystemPackage` report per run.

### Validation Checks

| Check | What It Verifies |
|---|---|
| **Sampling / ASM Band-limit** | Ensures the simulation grid satisfies the Angular Spectrum Method (ASM) spatial-frequency band-limit. Fails if edge energy ratio exceeds 0.20, meaning significant field power has reached the window boundary and wrapped around. |
| **Energy Conservation** | Confirms that energy is conserved through each propagation step. Computes relative error between input and output intensity integrals over a padded FFT window. Fails if `rel_err > 2%`. |
| **Absolute Power / Photon Budget** | Traces optical power from source (`P_source`) through diffraction and capture fraction to the detector, then converts to photon flux given exposure time and quantum efficiency (QE). Flags designs where photon count is too low for reliable detection. |
| **SNR Model** | Estimates signal-to-noise ratio using a combined noise model: shot noise (Poisson), read noise, and dark current. Reports per-pixel SNR and flags if it falls below a usable threshold. |
| **Monte Carlo Tolerance Analysis** | Applies random perturbations (layer shift, rotation, axial z-error, surface height noise, phase screen, PRNU, crosstalk) across N trials and computes a pass rate. Target pass rate is configurable; a value below the threshold flags the design as fabrication-sensitive. |

## Output: SystemPackage

Each run writes a timestamped folder under `SystemPackage/` containing:

```
SystemPackage/
  SYS_<ISO-timestamp>_<hash>/
    system_spec.json        # Grid, geometry, z-planes
    illumination_spec.json  # Spectrum, power model, coherence
    mask_spec.json          # Material, fabrication constraints, height maps
    detector_spec.json      # Pixel pitch, QE, noise parameters
    engine_spec.json        # ASM settings, FFT norm, bandlimit policy
    feasibility_report.json # Per-check pass/fail + all numerical results
    artifacts/
      arrays/               # .npy/.npz field arrays (phase masks, intensities)
      figures/              # Plots (edge check, SNR map, MC worst cases, etc.)
      tables/               # JSON/CSV summaries (sampling diagnostics, SPD bins, etc.)
      logs/                 # env.json (Python/library versions for reproducibility)
```

The `feasibility_report.json` is the primary machine-readable artifact. It contains per-check numerical results and a top-level `pass_fail` block with individual booleans (`sampling_ok`, `energy_ok`, `power_ok`, `snr_ok`, `tolerances_ok`) and a composite `overall_pass`.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10+ is recommended. No deep learning framework (PyTorch/TensorFlow) is required for the feasibility evaluator — it uses only NumPy and SciPy.

## Usage

Open and run the main notebook:

```bash
jupyter notebook "D2NN_Description_Generator-v2.ipynb"
```

Run all cells top-to-bottom. The final cell writes the `SystemPackage` for that configuration. Modify the design parameters block near the top of the notebook to evaluate different geometries.

## Reference

> X. Lin, Y. Rivenson, N. T. Yardimci, M. Veli, Y. Luo, M. Jarrahi, and A. Ozcan,
> "All-optical machine learning using diffractive deep neural networks,"
> *Science*, vol. 361, no. 6406, pp. 1004–1008, 2018.
> DOI: [10.1126/science.aat8084](https://doi.org/10.1126/science.aat8084)

PDFs of the paper and supplementary material are stored in `paper/`.

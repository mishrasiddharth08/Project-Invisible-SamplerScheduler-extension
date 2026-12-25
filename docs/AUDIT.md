# SamplerScheduler 1.3.1 verification

December 25, 2026 · Forge Neo · Python 3.13 · PyTorch 2.13.0 · RTX 5090

All 54 extension samplers produced a 512 × 512 image on Qwen Image 2.1 INT8.
The real-model sweep rotated through the 10 schedulers. Every pair was checked
on CPU with a synthetic denoiser. The two Forge-owned Euler CFG++ entries stayed
in place and are excluded from the counts.

## Checks

| Check | Passed | What was tested |
| --- | ---: | --- |
| Unit tests | 72 | Curves, invalid settings, progress, registry, upstream names and Diffusers comparisons |
| Forge smoke on CPU | 208 | 108 sampler calls and 100 scheduler cases |
| Forge CPU matrix | 1,836 | 1,080 pairs across two prediction types, 432 step-count cases and 324 two-image precision cases |
| Repeat checks within the matrix | 108 | Same seed, same output, same call and callback counts |
| Targeted Forge groups | 5 | Registry rollback, masks, numerical edge cases, RES4LYF and cancellation / hires hooks |
| Lifecycle | 1 | Startup, duplicate entry, settings, hide list, ownership and unload |
| Local Qwen API calls | 105 | 23 baseline and 82 candidate requests, including warmups and repeated cases |

The [1.3.0 baseline](https://github.com/mishrasiddharth08/Project-Invisible-SamplerScheduler-extension/commit/098f17e53a5b17c86f1a07b8a107d53421f140ce)
had two one-step failures in Refined Exponential Solver and 13 flow failures
with repeated Laplace levels. Direct low-precision calls had eight SA Solver
dtype errors and 48 output promotions. The updated Forge factory preserves the
requested output dtype. Internal solver arithmetic can still use higher precision.
These results cover this host and these inputs. No skipped matrix rows.

## How to read the matrix

Each **OK** represents two eight-step Forge factory runs with the real schedule
lookup and a synthetic epsilon or flow predictor. **Bounds** means Forge resolves
the schedule but passes the model endpoints to DPM fast or DPM adaptive.
Neither uses the selected curve. They choose their own internal steps.
The final column records the real checkpoint test at five requested steps.
The other CPU cases use 1, 2, 5 and 20 steps plus batches of two with float16,
bfloat16 and float32 latents. The synthetic latent grid is 7 × 9.

| Sampler | Qwen 2.1 | Ideogram4 | Cosine | CosineExp | Phi | Laplace | Karras Dyn | Custom | Tan | Beta57 | Qwen GPU run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gradient Estimation | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Qwen 2.1 Dynamic |
| Gradient Estimation CFG++ | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Ideogram4Scheduler |
| SEEDS 2 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Cosine |
| SEEDS 3 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | CosineExponential blend |
| SA Solver | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Phi |
| SA Solver PECE | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Laplace |
| DPM++ SDE CFG++ | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Karras Dynamic |
| EXP Heun 2 x0 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Custom |
| EXP Heun 2 x0 SDE | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Tan |
| Res Multistep CFG++ | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Beta57 |
| Res Multistep A | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Qwen 2.1 Dynamic |
| Res Multistep A CFG++ | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Ideogram4Scheduler |
| Euler A2 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Cosine |
| Refined Exponential Solver | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | CosineExponential blend |
| DPM++ 4M SDE | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Phi |
| Euler Dy CFG++ | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Laplace |
| Euler SMEA Dy CFG++ | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Karras Dynamic |
| iPNDM | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Custom |
| iPNDM V | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Tan |
| DEIS | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Beta57 |
| DDPM | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Qwen 2.1 Dynamic |
| Heun++2 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Ideogram4Scheduler |
| DPM2 a | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Cosine |
| DPM fast | Bounds | Bounds | Bounds | Bounds | Bounds | Bounds | Bounds | Bounds | Bounds | Bounds | CosineExponential blend |
| DPM adaptive | Bounds | Bounds | Bounds | Bounds | Bounds | Bounds | Bounds | Bounds | Bounds | Bounds | Phi |
| DPM++ 2M SDE Heun | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Laplace |
| AB3 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Karras Dynamic |
| DPM++ 2S a | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Custom |
| DPM++ 2S a CFG++ | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Tan |
| CFG++ UD10 AB | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Beta57 |
| UniPC BH2 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Qwen 2.1 Dynamic |
| DPM++ 2M Sharp | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Ideogram4Scheduler |
| DPM++ 2M SDE GPU Sharp | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Cosine |
| SEEDS 2 Sharp | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | CosineExponential blend |
| RES 2S NC | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Phi |
| RES 2M NC | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Laplace |
| RES 2S NC Sharp | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Karras Dynamic |
| RES 2M NC Sharp | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Custom |
| RES 2M (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Tan |
| RES 3M (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Beta57 |
| RES 2S (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Qwen 2.1 Dynamic |
| RES 3S (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Ideogram4Scheduler |
| RES 5S (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Cosine |
| RES 6S (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | CosineExponential blend |
| RES 2M ODE (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Phi |
| RES 3M ODE (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Laplace |
| RES 2S ODE (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Karras Dynamic |
| RES 3S ODE (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Custom |
| RES 5S ODE (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Tan |
| RES 6S ODE (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Beta57 |
| DEIS 2M (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Qwen 2.1 Dynamic |
| DEIS 3M (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Ideogram4Scheduler |
| DEIS 2M ODE (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | Cosine |
| DEIS 3M ODE (RES4LYF) | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | CosineExponential blend |

## Output and timing

The txt2img checks used seed 25122026, CFG 1 and distilled CFG 0.69. They
verified the requested sampler, scheduler, step count, seed, dimensions and
non-flat RGB channels. They do not certify artistic quality. The extra
768 × 768 checks covered Refined Exponential Solver and Euler Dy CFG++ at 18
steps, plus iPNDM V with Tan at 30 steps. The two AB3 repeats matched exactly.

Of 23 matched before/after requests, 19 had identical RGB bytes. All four
changes were Refined Exponential Solver, where the last denoise now receives
the last positive noise level. The previous five-step iPNDM V + Tan result
had low contrast on both builds. Minimum RGB channel standard deviation rose
from 3.2 at five steps to 58.2 at 12 steps. Selecting Qwen 2.1 Dynamic gave
49.7 at five steps on the same prompt. This is one example.

Median request duration in seconds for three interleaved six-step runs per
method at 512 × 512 with Qwen 2.1 Dynamic. The builds ran in separate
processes. Timing includes the local API response. Model load was excluded.

| Sampler | 1.3.0 | 1.3.1 | Change |
| --- | ---: | ---: | ---: |
| Refined Exponential Solver | 1.064 | 1.174 | +10.4% |
| Euler Dy CFG++ | 0.807 | 0.922 | +14.2% |
| RES 2M ODE (RES4LYF) | 1.110 | 1.243 | +11.9% |

These short runs were slower. There is no demonstrated end-to-end speedup.
The update avoids unnecessary noise draws, mask copies and discarded RES4LYF
resume buffers. Hardware load, model and resolution affect total runtime.

## Reproduction

Use Forge's Python environment from the repository root. Set `PI_FORGE_ROOT`
to the Forge checkout. Run each script in its own process. Give Forge a
separate writable test directory with `--data-dir`. Set `PI_TEST_OUTPUT`
and `PI_MATRIX_OUTPUT` to separate JSON file paths outside the checkout.
The unit suite needs pytest and Diffusers. The integration scripts require
the Forge modules and their bundled dependencies.

```text
python -m pytest -q tests
python tests/forge_lifecycle.py --cpu --data-dir TEST_DIR
python tests/forge_smoke.py --cpu --data-dir TEST_DIR
python tests/forge_regressions.py --cpu --data-dir TEST_DIR
python tests/forge_matrix.py --cpu --data-dir TEST_DIR
```

The scripts above run without checkpoint inference. The separate GPU results
came from a local Forge instance using the txt2img API. No images are included.
[Upstream references](UPSTREAM.md) and [component notices](../NOTICE) describe
the sources and remaining license questions.

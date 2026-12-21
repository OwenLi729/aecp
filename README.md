# Sequential prediction on DDXPlus

Compare Naive, Bonferroni, Equal-COINS, Conformal Information Pursuit (C-IP) and CaRDI on the same simulated patients. The target is the single primary pathology among 49 diagnoses. All five baselines run with the structured predictor.

## Remaining work for the full comparison

1. Implement ASCP and pass its prediction sets and query histories to the shared evaluator.
2. Add an LLM harness for C-IP history scoring and CaRDI intake priors. Use the same scoring configuration for calibration and testing, and recalibrate after changing models.
3. Extend DDXPlus only if the chosen protocol needs more than binary answers. The current five methods share the binary representation. Full evidence support would require categorical and multi-valued answers plus parent-dependent question availability.

## Run

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/ruff check .
.venv/bin/python -m pytest -q
.venv/bin/python -m baseline.experiment
```

The runner downloads missing English [DDXPlus](https://github.com/mila-iqia/ddxplus) files from [Figshare v2](https://doi.org/10.6084/m9.figshare.22687585.v2) into `data/ddxplus/`. It verifies all five files against the release MD5 values in `baseline/release.json` and streams the CSVs from the ZIPs. To prepare data alone, run `.venv/bin/python -m baseline.data`. Use `--data DIR` for an existing release. Results go to `results/ddxplus/`. Use a fresh directory for each run.

```sh
.venv/bin/python -m baseline.experiment --test-size 20 --budget 3 --simulations 16 --output results/smoke
.venv/bin/python -m baseline.experiment --seed 1 --output results/seed1
```

## Shared protocol and choices

- Defaults use seed 0 and alpha 0.10. Sample without replacement from each official split, with 100,000 training patients, 2,000 validation patients for calibration and 490 test patients. Sampling is independent of labels. Each seed gives one comparison. The test sample is small for rare labels.
- Stage 0 includes age, sex and the initial positive finding. Stages 1–10 allow one more question each. The common question bank uses all 208 binary findings, excluding the initial and previously asked questions. We omit the 10 categorical and five multi-valued fields. Five binary findings have a missing parent ID in the metadata. We allow those questions directly. CaRDI's original query adapter checks parent positivity.
- All methods use a training-fitted diagnostic model with add-one smoothing, decade age bins (100+ pooled), sex and independent Bernoulli likelihoods conditional on the disease. Both yes and no answers update the posterior. Unqueried findings contribute nothing. The optional `--regularization-c 0.1` replaces diagnostic intake with logistic regression on numeric age and one-hot sex and initial finding, retaining Bayesian updates. This option requires every label in training.
- Naive, Bonferroni and COINS share patient-specific uniform random question permutations, scores of one minus posterior probability, and independent uniform tie marks per patient and stage. Their output is the running intersection. Naive uses alpha each time. Bonferroni divides alpha by all 11 stages including intake. The adaptive methods use their native sets, allowing re-entry. Both calibrate on random histories, so their adaptive coverage is empirical.

## Implementations and departures from the papers

### [COINS](https://arxiv.org/pdf/2609.07112v1)

I could not locate an official implementation in v1 or a public author repository. This implements Equal-COINS from sections 3 and 6, using the reusable survivor thresholds in equations 8–9. Divide floor((n + 1) × alpha) exclusions evenly over stages, assigning the remainder to the earliest stages. At each stage remove the allotted number of highest-scoring surviving calibration rows. A zero count gives an infinite cutoff. Tests compare these thresholds with explicit augmented candidate elimination, including tied scores. No utility tuning (Vopt), branchwise allocation or localization is used.

### [C-IP](https://arxiv.org/abs/2507.03279)

The [paper repository](https://github.com/ryanchankh/ConformalInformationPursuit) points to [Conformal-IP](https://github.com/ryanchankh/Conformal-IP/tree/ed7fb6664b5019d9ceae7da4c002651ff78b84b2/src/20q). We ported the closed binary query logic in `20q_conformal_closed_binary.py` and `20q_conformal_thresholds_closed_binary.py` to NumPy. We use the authors' higher empirical quantile of negative true-label probability at each length and inclusive threshold. The query criterion uses the included and excluded conditional log sizes in their entropy bound. We drop the query-independent entropy term.

The upstream scripts use language-model logits and sampled label/answer pairs. We integrate over both answers and all labels under the current structured model, using training size for the finite-sample term. We evaluate all remaining questions and use the first minimum in metadata order. We follow the full question budget. This is a DDXPlus adaptation.

### [CaRDI](https://arxiv.org/pdf/2608.27847)

The [official repository](https://anonymous.4open.science/r/CaRDI-A940/README.md) returned HTTP 403 here. We used the supplied CaRDI-A940.zip instead. Its SHA-256 is `cfbd1e1721d50b0f66a8506c7b2cf90cfc7b0a7631e497756bd9cf2c4f585240`.

- [Vendored code](baseline/vendor/cardi/) includes the upstream Apache-2.0 license, clinical risk and planning helpers (formatting and header edits only), threshold selection extracted from `experiment.py` and joint MCTS adapted from `dual_experiment.py`. We batch and cache binary branches, simplify the one-step calculation and omit upstream diagnostics, model loading and the CLI. Search uses depth two, 200 simulations, eight candidates from the top eight diseases per belief, PUCT 1.4 and question cost 0.02. The last question uses exact expected values. Commit freezes the returned set for all remaining stages.
- We use structured intake without external LLM scores or GPU inference. The safety model fits fractional differential weights. Retain masses above 0.01, insert the primary with weight 0.01 if missing and normalize. Test differentials are never used for prediction. Severity levels 1–2 receive double omission weight. Primary error and weighted omission each contribute half the loss.
- The first half of validation selects turn-specific thresholds with delta equal to alpha. The second half calibrates the upper risk using residual order statistics. This gives 1,000 cases each by default versus 441 each in the paper. Small cohorts can force a zero threshold and all-label sets. The returned set always includes the diagnostic leader. CaRDI calibrates clinical loss, so its risk target differs from primary-label miscoverage. These runs do not reproduce the paper's LLM results.

## Reading the comparison

- `summary.csv` reports the current set's miscoverage, cumulative probability of any miss through each stage, mean set size and actual mean questions asked. For nested outputs the two miss rates coincide. `raw_miscoverage` also measures the stage cutoff before intersection. For COINS this cutoff is fitted on survivors.
- `label_coverage.csv` reports current and uninterrupted coverage by true pathology, stage and method. Blank coverage means zero test cases. Counts are included. `label_coverage.png` compares all diagnoses at the last stage, with gray rows for absent diagnoses. No label-conditional guarantee is assumed.
- `stage_metrics.png` and `.pdf` plot the stage curves. Dotted lines indicate alpha. `run.json` holds settings, mappings, release identifiers, COINS allocations and adaptive thresholds. `traces.npz` contains zero-based split row indices, test labels, query indices (−1 after stopping) and Boolean sets indexed by patient, stage and class.
- For a future adaptive method, compare set sizes at comparable cumulative miscoverage and question use against C-IP and CaRDI. For a fixed policy, reuse the random sequences and compare against COINS. The shared evaluator in `baseline.metrics.compare` accepts either nested or revisable sets.

Regenerate all plots from a saved run with `.venv/bin/python -m baseline.plotting --results results/ddxplus`.

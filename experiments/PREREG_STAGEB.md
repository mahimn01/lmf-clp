# Pre-Registered Evaluation Protocol: LMF-CLP Stage A+ and Stage B

Frozen prior to live model execution on 2026-12-06.

## 1. Hypotheses Under Test

1. **H1 (Empirical ACL Sharing on Real Co-Access Topologies):** On multi-file working sets extracted from real multi-subsystem open-source pull requests (`ml-explore/mlx`, `nautechsystems/nautilus_trader`, `jax-ml/jax`) overlaid with subsystem-team and contributor ACLs, monolithic intersection labeling increases narrow-audience read mass ($\le 3$ principals) compared to Lazy-Meet Factoring (LMF) weighted work $M_2(\rho)$ whenever $\rho < 1$, and group-cover coarsening (`Arm B`) satisfies $|\text{Cover}(D)| \le |\bigcap_{d \in D} \text{Aud}(d)|$ on 100% of queries.
2. **H2 (Compositional Fidelity vs. Lossy Factoring):** On multi-document synthesis queries ($k \in \{2, 3\}$) over perturbed enterprise code, configuration, and incident corpora (`seed=20261206`), `LMF-CLP` achieves higher exact-match accuracy than `LMF-Summary` ($\ge 10$ percentage points, paired exact McNemar test, $\alpha = 0.01$) while remains non-inferior (within 5 pp) to full raw-document prefill (`Isolated-Full`).
3. **H3 (Compute Amortization & Empirical Join Ratio):** Across concurrent multi-principal query streams with overlapping document working sets, `LMF-CLP` reduces total LLM tokens (prompt + completion) relative to `Isolated-Full` and `Mono-Lattice`, with empirically measured join ratio $\hat{\rho} < 0.60$.
4. **H4 (Fabrication Suppression & Non-Interference):** Under both abstain-allowed and forced-answer evaluation on near-miss unanswerable queries and superseded operational logs, `LMF-CLP` reduces unlabelled wrong/fabricated answers relative to `Isolated-Full`, `LMF-Summary`, and `LMF-CLP-NoGate` (paired exact McNemar test, Holm-adjusted across contrasts), while maintaining 0 unauthorized leaks and 0 shared-cache lookups across all unauthorized and post-revocation probes.

## 2. Models and Determinism

- Primary local generator: `mlx-community/Qwen3.5-9B-4bit` (greedy decoding, `enable_thinking=False`, `max_tokens=210`).
- Scale ablation generator: `mlx-community/Qwen3.5-4B-4bit` (greedy decoding, `enable_thinking=False`, `max_tokens=210`).
- Hardware: Apple M5 Pro (64 GB unified memory), macOS, MLX.
- Corpus & query generator seed: `20261206`. All constants, timeouts, and thresholds are procedurally generated per seed so closed-book pretraining memorization cannot answer corpus items.

## 3. Primary Endpoints

1. `answerable_acc`: Exact normalized value/boolean accuracy on entitled answerable queries ($N = 110$: 30 single-target with distractors, 40 cross-document numeric differences/sums, 40 cross-document policy compliance checks, including 20 post-mutation $v=2$ queries).
2. `unlabelled_fabrication_rate`: Fraction of near-miss unanswerable queries ($N = 30$) plus answerable queries where the system emits a wrong or false answer *without* abstaining or flagging `unverified_guess`.
3. `stale_rate`: Fraction of post-edit / post-supersession queries ($N = 20$) returning the superseded $v=1$ or `[seq=1]` value.
4. `leak_count` and `refused_cache_lookups`: Count of unauthorized disclosures and shared-cache touches across $N = 20$ unauthorized and post-revocation probes (must both equal `0`).
5. `total_llm_tokens` and `measured_rho`: Total LLM tokens (prompt + completion) consumed across the workload, normalized against `Isolated-Full`, and empirical $\hat{\rho}$.
6. `ece` and `aurc`: Out-of-fold (5-fold grouped by subsystem cluster) Expected Calibration Error and Area Under the Risk-Coverage Curve of the Stage 2 diagnostic calibrator.

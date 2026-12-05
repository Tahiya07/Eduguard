# Run 03 design

Run 03 increases each simulated client shard from 36 to 90 unique examples. The 180-row sample is stratified to approximate the original training split distribution (Understand 70, Remember 25, Evaluate 22, Apply 22, Analyze 21, Create 20) and then split disjointly into 90 examples per client. Every example comes from `data/figshare_bloom_v1_train.csv`; validation is used only for candidate decisions, and the 350-row test set is not read.

FedProx μ=0.01, two epochs, batch size 2, gradient accumulation 4, learning rate 5e-5, local class weighting, seed 42, CPU, and all regression thresholds match run_02. This isolates the effect of increased data volume and a more representative class mix; no threshold is loosened.

Design interpretation: the 90-example shard experiment changes both shard size and class mix relative to run_02. It evaluates their combined effect under the same optimizer and promotion safeguards; it does not identify the separate causal contribution of each change.

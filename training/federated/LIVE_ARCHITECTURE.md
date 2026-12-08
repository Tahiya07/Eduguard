# Federated self-training (packaged architecture)

Matches `eduguard_federated_architecture.pdf` (the PDF draws **8** clients as an example; runtime is **n** clients):

1. **Global model** `w(t)` = deployed FedProx IID r20 Bloom classifier  
2. **Broadcast** shared LoRA adapter (`POST /teacher/federated/init`)  
3. **Clients** `k = 1…n` each train on `n_k ≥ 30` verified Bloom labels with **FedProx** (30 is the architecture minimum; more labels are allowed and weigh more in FedAvg)  
4. **Upload** weight / LoRA deltas only (`data/federated_local/outgoing/*.json`)  
5. **Coordinator** aggregates with sample-weighted FedAvg `∑ (n_k/n) w_k` over whatever sites reported (`FL_MIN_SITES`, default 2) (`POST /teacher/federated/aggregate`)  
6. **Promote / redeploy** after held-out gate (`POST /teacher/federated/promote`)

Implementation entry points:

- Library: `federated_live.py` (also used by the packaged app)
- CLI: `python -m training.federated.local_round {init|train|aggregate|promote}`
- Teacher Studio: client update modal + coordinator panel

Raw questions never leave the client. Bundles are integrity-hashed, not encrypted, and carry no DP claim.

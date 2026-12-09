# One-shot policy comparison

| Scenario | Policy input and action | Primary metric |
|---|---|---|
| Satellite RSMA | Delayed beam gains and reference geometry determine powers for one common and three private streams. | Sum of user rates meeting the configured threshold, averaged within each pass and then equally across test passes, in bit/s/Hz. |
| UAV downlink | Position, remaining time and per-user features determine one move and one scheduled user at each decision. | Mean throughput across all active users, including unserved users, then averaged equally across test layouts, in Mbit/s. |

**One model call.** The prompt specifies the observation layout, action semantics, network
dimensions and numerical reply format. The satellite actor uses two Tanh layers and a softmax
scaled by the transmit power. The UAV actor uses two Tanh layers and separate argmax decisions
for movement and scheduling. The model assigns numerical weights to zero-initialized tensors.
A valid reply is frozen before scoring. The request contains the task specification only.
All inference during simulation runs locally.

**PPO comparison.** The satellite baseline learns a Dirichlet power policy from the training
passes. The fixed-size UAV baseline learns a movement and scheduling policy from training
layouts 0–255. Checkpoint selection uses validation scores. Satellite testing uses the YAML
test split. UAV testing uses layouts 20000–20031. Both policies see the same observations and
are scored with the same physics, layout seeds and mission duration for their scenario.
A run's scores depend on the generated weights, the PPO training budget and the split.

**PPO budgets.** The README commands specify a short demonstration budget for each task.
For longer comparisons, use the YAML settings or specify your own PPO budget with
`--updates` or `--episodes`. Both training commands also accept `--device cuda:0`.

**Model assumptions.** The satellite channel uses a 600 km circular orbit, clear-sky LoS,
four coherent Ka-band beam ports, three fixed receivers and a precoder held fixed during a
pass. The default precoder is MMSE. The UAV uses a single-layer NR downlink, a full-band TDMA
grant, free-space LoS and midpoint link sampling. Each test layout has four users and a
64-second mission under the default configuration.

The satellite link budget follows [3GPP TR 38.821](https://atisorg.s3.amazonaws.com/archive/3gpp-documents/Rel16/ATIS.3GPP.38.821.V1600.pdf).
The 20 GHz zenith gas-loss constant was taken from the OpenNTN 2.1.0 implementation of
ITU-R P.676-10 Annex 2. The active channel generator in this demo uses PyTorch.
The UAV mission follows the trajectory and scheduling setting of
[Wu, Zeng and Zhang](https://arxiv.org/abs/1704.01765).

# RLBOTSLOT

An experimental project for training Rocket League bots in simulation. Full training and competitive performance are not verified. Some components are still disconnected from the main training loop.

## Setup and checks

Create an isolated environment and install the dependencies appropriate to your
platform. The full research stack is declared in `requirements.txt`:

```sh
git clone https://github.com/KillianM00/RLBOTSLOT.git
cd RLBOTSLOT
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For component tests and a synthetic smoke check without the simulator or replay
parser, a smaller environment can use:

```sh
python -m pip install torch numpy pytest hdbscan scikit-learn
python -m pytest tests -q
python train.py --dry-run --disable-replays --disable-wandb --n-workers 1
```

The dry run exercises neural-network and reward components with synthetic inputs.
It does not run a RocketSim match or establish training performance. The scripts
under `scripts/` contain hardware-specific setup examples; review them before use.

Validation on November 3, 2026: the CPU synthetic smoke check passed. The existing
component suite returned **46 passed, 5 failed**. Failures concern inactive-expert
masking expectations and ball-control, goal/concede, and shot-reward checks.
These are unresolved test/implementation mismatches; this repository is not
presented as having a passing full test suite.

For replay downloads or external experiment logging, copy `.env.example` to
`.env` and supply your own credentials. Keep `.env`, replay files, the replay
database, checkpoints, and logs out of Git. Disable replays and logging when
those services are unnecessary.

With the full stack installed, the available training modes include:

```sh
python train.py --disable-replays --disable-wandb --n-workers 4
python train.py --autoresearch --autoresearch-experiments 10 \
  --disable-replays --disable-wandb --n-workers 4
```

For reproducible comparisons, record the commit, dependencies, hardware, random
seeds, worker count, timestep budget, evaluation opponents, and resulting metrics.
Use held-out evaluation rather than training reward alone.

## Current limits

- The training wrapper uses its own policy; it does not train the separate Professor network.
- The main loop still uses placeholder progress metrics.
- The five-stage curriculum and automated experiments need full simulator testing.
- `docs/PLAN.md` contains proposed work and unverified performance targets.

## Licensing

No project-wide license has been selected for the original code. Dependencies
and third-party replay data retain their own terms. Contact the maintainer before
reuse.

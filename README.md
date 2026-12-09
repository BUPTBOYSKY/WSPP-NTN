# Satellite RSMA and UAV downlink experiments

The satellite scenario allocates power between one common stream and three private streams
on a recorded LEO pass. The UAV scenario jointly selects a flight direction and a ground user
throughout a finite mission. Each scenario compares a policy written by an LLM in one API
response with a PPO policy trained on that scenario. Generate both policies locally.

## Set up the environment

Run the examples from the project root in a Python 3.12 environment.

```bash
conda create -n rsma-ntn python=3.12 pip
conda activate rsma-ntn
python -m pip install -e . -r src/uav/requirements.txt
```

## Select the scenario

Use [the satellite YAML](config/satellite.yaml) or [the UAV YAML](config/uav.yaml).
The entry points resolve paths relative to the project root. Generate the satellite traces
once before training or evaluating satellite policies.

```bash
python -m src.satellite.generate_traces --config config/satellite.yaml
```

The generator creates 32 clear-sky passes of 480 seconds at 10 Hz, split by seed into 16
training, 8 validation and 8 test passes. The UAV environment samples user layouts at reset.

## Train PPO

```bash
python train.py --config config/satellite.yaml --updates 40 --envs 8 --rollout-steps 256 --validate-every 5
python train.py --config config/uav.yaml --updates 40 --envs 8 --validate-every 5
```

These demo commands train for 81,920 satellite decisions and 20,480 UAV decisions. Omit the
budget overrides to use the YAML budgets of 5,000 satellite passes or 160 UAV updates with
16 environments. Both retain the best validation checkpoint. Use a fresh
`--out` directory for another run. See [the demo notes](docs/demo.md) for metrics and budgets.

## Generate policy weights with an LLM

Use a model on a Chat Completions-compatible endpoint. Set your key and model in the shell
or in a local `.env` file at the project root. Set `WSP_BASE_URL` if you use another provider.

```dotenv
WSP_API_KEY=your-api-key
WSP_MODEL=your-model-id
# WSP_BASE_URL=https://api.openai.com/v1
```

```bash
python run-llm.py --config config/satellite.yaml
python run-llm.py --config config/uav.yaml
```

Each command sends one request. The model supplies the numerical parameters, and the runner
checks their shapes and values before saving `policy.json` in the configured LLM output
directory. An incomplete or malformed answer ends that run. Use `--prepare-only` to print
the task prompt offline.

## Evaluate and compare

```bash
python eval.py --config config/satellite.yaml
python eval.py --config config/uav.yaml
```

Each command reads your generated LLM policy and validation-selected PPO checkpoint, then
prints their scores on the same held-out samples. Use `--compare llm` or `--compare ppo`
to evaluate either method independently. An explicit run path is supported, for example
`--compare llm=results/my_llm ppo=results/my_ppo`. Use `--out results/comparison.json`
to save a new comparison file.

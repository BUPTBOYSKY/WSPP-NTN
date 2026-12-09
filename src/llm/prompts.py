"""Public task descriptions for one model request per scenario."""

import json

from ..satellite.env import EnvConfig
from ..scenarios import ScenarioConfig


def task_spec(config: EnvConfig, hidden: int) -> dict:
    """Physical preset, observations, network shapes and scoring for satellite power allocation."""
    obs_dim = 12 + 3 * config.geometry_features
    return {
        'scenario': '600 km LEO, 20 GHz clear-sky pure LoS; 4 ideal coherent cooperative '
                    'beam ports, 3 fixed VSATs in distinct Earth-fixed cells; other beams off. '
                    f'Precoder: {config.codebook.value}, frozen at episode start. '
                    'Power actions do not affect channel evolution. '
                    'The YAML generation section sets pass duration and sampling rate.',
        'config': config.model_dump(mode='json'),
        'input': {
            'shape': [obs_dim],
            'layout': 'First 12 entries are 10*log10(q[k,j]) in row-major order: '
                      'index=4*k+j, k=0,1,2; j=0 common, j=k+1 user k private. '
                      'q[k,j]=abs(h_k^H w_j)^2 already includes receiver gain. '
                      'These are delayed gains; the reward uses true current gains.',
            'geometry': ('Last 3 entries: current central-reference elevation_deg/90, '
                         'raw Doppler_Hz/1000 (approaching positive), slant_range_m/2e6.'
                         if config.geometry_features else 'No geometry inputs.'),
        },
        'network': {
            'forward': 'a=tanh(W0 @ obs+b0); b=tanh(W2 @ a+b2); '
                       'z=W4 @ b+b4; power=Pt*softmax(z). All weights start at zero.',
            'tensor_shapes': {'0.weight': [hidden, obs_dim], '0.bias': [hidden],
                              '2.weight': [hidden, hidden], '2.bias': [hidden],
                              '4.weight': [4, hidden], '4.bias': [4]},
        },
        'scoring': {
            'noise': config.sigma2_watt,
            'power': 'p[0] common; p[k+1] private for user k. Nonnegative, sum=Pt.',
            'common_sinr_k': 'p[0]*q[k,0] / (sum_j=1..3 p[j]*q[k,j] + noise)',
            'private_sinr_k': 'p[k+1]*q[k,k+1] / '
                              '(sum_j=1..3,j!=k+1 p[j]*q[k,j] + noise)',
            'user_rate_k': 'min_l log2(1+common_sinr_l)/3 + log2(1+private_sinr_k)',
            'objective': 'sum_k user_rate_k * indicator(user_rate_k >= c_th). '
                         'This thresholded sum is the reward. Below-threshold users '
                         'are also counted separately as minimum-rate violations.',
        },
    }

def prompt_for(scene: ScenarioConfig) -> str:
    if scene.kind == "satellite":
        task = task_spec(scene.satellite(), scene.ppo["hidden"])
        task["sampling"] = {k: scene.generation[k] for k in ("duration_s", "decision_hz")}
        reply = (
            'Return {"explanation":"brief design","edits":[...]}. Each edit has keys "tensor" '
            'and "value", with optional "rows" and "cols" lists of integer indices. '
            'Tensor names are 0.weight, 0.bias, 2.weight, 2.bias, 4.weight and 4.bias. '
            'Omitted axes select the whole axis. '
            'A scalar fills the selected block, or supply its exact numeric array. Biases use '
            'rows only. Indices start at zero, and all unassigned entries stay zero.'
        )
    else:
        from .uav_actor import actor_spec
        from ..uav.spec import MEAN_RATE_OBJECTIVE

        task = actor_spec(scene.uav(), scene.ppo["hidden"])
        task["objective"] = MEAN_RATE_OBJECTIVE
        reply = (
            'Return {"explanation":"brief design","weights":{...}} with W1,b1,W2,b2,W3,b3. '
            'List the nonzero entries of each matrix as [row,column,value] and each bias '
            'as [index,value]. Use zero-based indices. An empty list means all zeros.'
        )
    return ("Design the numerical weights of this policy in a single response. "
            "Use the task specification alone. Return JSON with finite numbers. "
            + reply + "\n" + json.dumps(task, indent=2))

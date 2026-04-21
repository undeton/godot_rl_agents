import os
import pathlib
from typing import Any, List, Optional, Tuple, Union

import gymnasium as gym
import numpy as np
import ray
import yaml
from gymnasium.vector.utils import batch_space
from ray import tune
from ray.rllib.env.vector_env import VectorEnv
from ray.rllib.utils.typing import EnvActionType, EnvInfoDict, EnvObsType

from godot_rl.core.godot_env import GodotEnv


def _stack_obs_list(obs_list: List[Any]) -> Union[dict, np.ndarray]:
    """Stack per-agent observations into a batched structure for gymnasium.Env."""
    if not obs_list:
        return {}
    first = obs_list[0]
    if isinstance(first, dict):
        out: dict[str, np.ndarray] = {}
        for k in first.keys():
            stacked = []
            for o in obs_list:
                v = o[k]
                arr = np.asarray(v)
                stacked.append(arr)
            out[k] = np.stack(stacked, axis=0)
        return out
    return np.stack([np.asarray(o) for o in obs_list], axis=0)


def _merge_infos(infos: List[dict]) -> dict:
    if not infos:
        return {}
    if all(not d for d in infos):
        return {}
    keys: set[str] = set()
    for d in infos:
        keys.update(d.keys())
    merged: dict[str, Any] = {}
    for k in keys:
        vals = [d.get(k) for d in infos]
        if all(
            isinstance(v, (bool, int, float, np.bool_, np.integer, np.floating))
            or v is None
            for v in vals
        ):
            merged[k] = np.array(vals)
        else:
            merged[k] = vals
    return merged


class RayVectorGodotEnv(VectorEnv, gym.Env):
    """Vectorized Godot env for RLlib.

    Subclasses both :class:`~ray.rllib.env.vector_env.VectorEnv` (legacy RLlib) and
    :class:`gymnasium.Env` so Ray 2.47+ can register the env with ``gymnasium.make`` /
    ``make_vec`` (which require ``gymnasium.Env``).

    One Godot process exposes ``n`` in-game agents over a single TCP link. RLlib must
    therefore use ``num_envs_per_env_runner=1``; vectorization over agents is the leading
    batch dimension in :attr:`observation_space` / :attr:`action_space` (via
    :func:`~gymnasium.vector.utils.batch_space`).

    RLlib's :class:`~ray.rllib.env.vector_env.VectorEnvWrapper` calls :meth:`vector_reset`
    / :meth:`vector_step` and treats **each list item as one sub-environment**, not as
    one Godot agent. We therefore use ``VectorEnv(..., num_envs=1)`` and stack all Godot
    agents into a single batched observation per sub-env slot (see ``_stack_obs_list``).
    """

    metadata = {"render_modes": []}

    def __init__(self, port=10008, seed=0, config=None) -> None:
        config = config or {}
        extra_arguments = {
            key: value
            for key, value in config.items()
            if key
            not in ["env_path", "show_window", "action_repeat", "speedup", "seed", "port"]
        }

        self._env = GodotEnv(
            env_path=config["env_path"],
            port=port,
            seed=seed,
            show_window=config["show_window"],
            action_repeat=config["action_repeat"],
            speedup=config["speedup"],
            **extra_arguments,
        )
        self._n_agents = self._env.num_envs
        base_obs_space = self._env.observation_space
        base_act_space = self._env.action_space
        VectorEnv.__init__(self, base_obs_space, base_act_space, 1)
        gym.Env.__init__(self)
        self.observation_space = batch_space(base_obs_space, self._n_agents)
        self.action_space = batch_space(base_act_space, self._n_agents)
        self.obs = None

    def _actions_for_godot(self, actions: Any) -> np.ndarray:
        """Normalize actions from :meth:`gym.Env.step` vs :class:`VectorEnvWrapper`.

        ``gym.Env.step`` passes a per-agent ``object`` array of shape ``(n_agents,)``.
        RLlib's ``VectorEnvWrapper.send_actions`` passes ``[batched_action]`` (one
        entry per VectorEnv sub-environment). Godot always expects the former.
        """
        if isinstance(actions, (list, tuple)) and len(actions) == 1:
            return self._batched_action_to_object_array(actions[0])
        return np.asarray(actions, dtype=np.dtype(object))

    def vector_reset(
        self, *, seeds: Optional[List[int]] = None, options: Optional[List[dict]] = None
    ) -> Tuple[Any, Any]:
        seed = None
        if seeds is not None and len(seeds) > 0 and seeds[0] is not None:
            seed = seeds[0]
        raw_obs, info = self._env.reset(seed=seed)
        stacked = _stack_obs_list(raw_obs)
        self.obs = [stacked]
        if isinstance(info, list):
            return self.obs, [_merge_infos(info)]
        return self.obs, [info]

    def vector_step(
        self, actions: List[EnvActionType]
    ) -> Tuple[List[EnvObsType], List[float], List[bool], List[bool], List[EnvInfoDict]]:
        actions_arr = self._actions_for_godot(actions)
        raw_obs, reward, term, trunc, info = self._env.step(
            actions_arr, order_ij=True
        )
        stacked = _stack_obs_list(raw_obs)
        self.obs = [stacked]
        merged_info = _merge_infos(info) if isinstance(info, list) else info
        return (
            [stacked],
            [float(np.sum(reward, dtype=np.float64))],
            [bool(any(term))],
            [bool(any(trunc))],
            [merged_info],
        )

    def get_unwrapped(self):
        return [self._env]

    def reset_at(
        self,
        index: Optional[int] = None,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> EnvObsType:
        return self.obs[index], {}

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[Any, dict]:
        super().reset(seed=seed)
        seeds = [seed] * self.num_envs if seed is not None else None
        opts = [options] * self.num_envs if options is not None else None
        obs_list, infos = self.vector_reset(seeds=seeds, options=opts)
        assert len(obs_list) == 1
        return obs_list[0], infos[0] if infos else {}

    def _batched_action_to_object_array(self, action: Any) -> np.ndarray:
        """Turn a batched gymnasium action into the object array GodotEnv expects."""
        base = self._env.action_space
        n = self._n_agents
        if isinstance(base, gym.spaces.Tuple):
            if not isinstance(action, tuple):
                raise TypeError(
                    f"Expected tuple action for Tuple action space, got {type(action)}"
                )
            out = np.empty(n, dtype=object)
            for i in range(n):
                out[i] = tuple(np.asarray(part[i]) for part in action)
            return out
        if isinstance(base, gym.spaces.Dict):
            raise NotImplementedError(
                "Dict base action space is not supported by the gymnasium bridge; "
                "use Tuple/Box/MultiDiscrete from Godot."
            )
        arr = np.asarray(action)
        if arr.shape[0] != n:
            raise ValueError(
                f"Action batch leading dim {arr.shape[0]} does not match num_envs={n}"
            )
        out = np.empty(n, dtype=object)
        for i in range(n):
            out[i] = arr[i]
        return out

    def step(self, action: Any) -> Tuple[Any, Any, Any, Any, dict]:
        actions = self._batched_action_to_object_array(action)
        obs, rew, term, trunc, infos = self.vector_step(actions)
        assert len(obs) == 1
        return (
            obs[0],
            np.float32(rew[0]),
            np.bool_(term[0]),
            np.bool_(trunc[0]),
            infos[0] if infos else {},
        )

    def close(self):
        try:
            self._env.close()
        except Exception:
            pass

    def render(self):
        return None


def register_env():
    tune.register_env(
        "godot",
        lambda c: RayVectorGodotEnv(
            config=c,
            port=c.worker_index + GodotEnv.DEFAULT_PORT + 10,
            seed=c.worker_index + c["seed"],
        ),
    )


# Refactored section: Commented onnx section was removed as it was re-implemented in rllib_example.py


def rllib_training(args, extras):
    with open(args.config_file) as f:
        exp = yaml.safe_load(f)
    register_env()

    exp["config"]["env_config"]["env_path"] = args.env_path
    exp["config"]["env_config"]["seed"] = args.seed

    if args.env_path is not None:
        run_name = exp["algorithm"] + "/" + pathlib.Path(args.env_path).stem
    else:
        run_name = exp["algorithm"] + "/editor"
    print("run_name", run_name)

    if args.num_gpus is not None:
        exp["config"]["num_gpus"] = args.num_gpus

    if args.env_path is None:
        print("SETTING WORKERS TO 1")
        exp["config"]["num_workers"] = 1

    checkpoint_freq = 10

    exp["config"]["env_config"]["show_window"] = args.viz
    exp["config"]["env_config"]["speedup"] = args.speedup

    if args.eval or args.export:
        checkpoint_freq = 0
        exp["config"]["env_config"]["show_window"] = True
        exp["config"]["env_config"]["framerate"] = None
        exp["config"]["lr"] = 0.0
        exp["config"]["num_sgd_iter"] = 1
        exp["config"]["num_workers"] = 1
        exp["config"]["train_batch_size"] = 8192
        exp["config"]["sgd_minibatch_size"] = 128

        exp["config"]["explore"] = False
        exp["config"]["stop"]["training_iteration"] = 999999

    print(exp)

    ray.init(num_gpus=exp["config"]["num_gpus"] or 1)

    if not args.export:
        tune.run(
            exp["algorithm"],
            name=run_name,
            config=exp["config"],
            stop=exp["stop"],
            verbose=3,
            checkpoint_freq=checkpoint_freq,
            checkpoint_at_end=not args.eval,
            restore=args.restore,
            storage_path=os.path.abspath(args.experiment_dir) or os.path.abspath("logs/rllib"),
            trial_name_creator=lambda trial: (
                f"{args.experiment_name}"
                if args.experiment_name
                else f"{trial.trainable_name}_{trial.trial_id}"
            ),
        )
    if args.export:
        raise NotImplementedError("Use examples/rllib_example.py to export to onnx.")
        # rllib_export(args.restore)

    ray.shutdown()

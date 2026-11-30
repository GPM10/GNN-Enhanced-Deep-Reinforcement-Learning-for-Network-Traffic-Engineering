from dataclasses import asdict
from typing import Any, Dict

import numpy as np

from .cloud_edge_env import CloudEdgeEnv


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    return value


def snapshot_environment(env: CloudEdgeEnv, event: Dict[str, Any]) -> Dict[str, Any]:
    current_request = asdict(env.current_request) if env.current_request else None
    nodes = []
    for node in env.nodes:
        data = env.graph.nodes[node]
        nodes.append(
            {
                "id": node,
                "type": data["node_type"],
                "cpu_capacity": data["cpu_capacity"],
                "cpu_used": data["cpu_used"],
                "ram_capacity": data["ram_capacity"],
                "ram_used": data["ram_used"],
                "online": data["online"],
            }
        )
    links = []
    for source, target in env.edges:
        data = env.graph[source][target]
        links.append(
            {
                "source": source,
                "target": target,
                "capacity": data["capacity"],
                "load": data["load"],
                "base_latency": data["base_latency"],
            }
        )
    active_services = [
        {
            "request_id": placement.request.request_id,
            "service_type": placement.request.service_type,
            "source": placement.request.source,
            "host": placement.host,
            "path": list(placement.path),
            "finish_time": placement.finish_time,
            "latency": placement.latency,
        }
        for placement in env.active_placements
    ]
    info = env._get_info()
    metrics = {
        key: _json_value(value)
        for key, value in info.items()
        if key != "action_mask"
    }
    return {
        "time": env.time,
        "request_index": env.request_index,
        "current_request": current_request,
        "event": _json_value(event),
        "nodes": nodes,
        "links": links,
        "active_services": active_services,
        "metrics": metrics,
    }


def record_allocator_episode(env, allocator, seed=0, method="allocator"):
    _, info = env.reset(seed=seed)
    frames = [snapshot_environment(env, {"decision": "reset"})]
    total_reward = 0.0
    terminated = env.current_request is None
    while not terminated:
        request = asdict(env.current_request)
        action = allocator.select_action(env)
        _, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        event = {
            "request": request,
            "action": int(action),
            "reward": reward,
            **{
                key: value
                for key, value in info.items()
                if key
                in {"decision", "host", "latency", "path", "reason"}
            },
        }
        frames.append(snapshot_environment(env, event))
        if truncated:
            break
    return _episode_trace(method, seed, total_reward, frames)


def record_ppo_episode(env, model, seed=0, method="centralized_ppo"):
    observation, info = env.reset(seed=seed)
    frames = [snapshot_environment(env, {"decision": "reset"})]
    total_reward = 0.0
    terminated = env.current_request is None
    while not terminated:
        request = asdict(env.current_request)
        action, _ = model.predict(
            observation,
            action_masks=env.action_masks(),
            deterministic=True,
        )
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        event = {
            "request": request,
            "action": int(action),
            "reward": reward,
            **{
                key: value
                for key, value in info.items()
                if key
                in {"decision", "host", "latency", "path", "reason"}
            },
        }
        frames.append(snapshot_environment(env, event))
        if truncated:
            break
    return _episode_trace(method, seed, total_reward, frames)


def _episode_trace(method, seed, total_reward, frames):
    final_metrics = dict(frames[-1]["metrics"])
    final_metrics["total_reward"] = total_reward
    return {
        "method": method,
        "seed": seed,
        "summary": final_metrics,
        "frames": frames,
    }

"""Environments for the mc-ai mod: one step = one action per bot, then spec.FRAME_SKIP ticks.

- `MultiBotVecEnv`: for training. Several servers, several bots on each, all stepped together:
  the step goes out to every server before any reply is read, so the servers work in parallel,
  and a worker process per server decodes its replies, so that happens in parallel too.
- `MinecraftEnv`: one bot on one server, a plain Gymnasium env (play.py, check_env.py).

The task (tasks.py) decides how episodes start, the reward and when they end; the observation
and action formats are spec.py's, the same for every task.
"""

import json
import multiprocessing as mp
import socket

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import VecEnv

import spec
from tasks import Task


class Bridge:
    """Line-delimited JSON over TCP to the mod."""

    def __init__(self, host="127.0.0.1", port=5555, timeout=180.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.file = self.sock.makefile("rw", encoding="utf-8", newline="\n")

    def send(self, msg):
        self.file.write(json.dumps(msg) + "\n")
        self.file.flush()

    def recv(self):
        line = self.file.readline()
        if not line:
            raise ConnectionError("the mod closed the connection")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def call(self, msg):
        self.send(msg)
        return self.recv()

    def close(self):
        try:
            self.send({"cmd": "close"})
        except OSError:
            pass
        self.sock.close()


class BotServer:
    """The bots on one server and their episode bookkeeping."""

    def __init__(self, port, n_bots, make_task, tick_rate):
        self.port = port
        self.bridge = Bridge(port=port)
        reply = self.bridge.call({"cmd": "config", "bots": n_bots, "frame_skip": spec.FRAME_SKIP, "tick_rate": tick_rate})
        self.table = spec.Table.load(reply["table"])
        self.n = n_bots
        self.tasks = [make_task() for _ in range(n_bots)]
        for t in self.tasks:
            t.table = self.table
        self.raw = [None] * n_bots
        self.prev_action = np.tile(spec.NOOP, (n_bots, 1))
        self.steps = np.zeros(n_bots, np.int64)
        self.returns = np.zeros(n_bots)
        self.last_reward = np.zeros(n_bots)
        self.metrics = [{} for _ in range(n_bots)]
        self.chat = []

    def send_reset(self, bots):
        # Bots on one server share a task type, so one reset message serves them all.
        self.bridge.send({"cmd": "reset", "bots": list(bots), **self.tasks[bots[0]].reset_msg()})

    def finish_reset(self, bots):
        for i, raw in zip(bots, self.bridge.recv()["obs"]):
            self.raw[i] = raw
            self.tasks[i].start(raw)
            self.prev_action[i] = spec.NOOP
            self.steps[i] = 0
            self.returns[i] = 0.0
            self.last_reward[i] = 0.0
            self.metrics[i] = {}

    def send_step(self, actions):
        display = [f"{t.name} · reward {r:+.2f} · return {g:+.1f}"
                   for t, r, g in zip(self.tasks, self.last_reward, self.returns)]
        self.bridge.send({"cmd": "step", "actions": [spec.to_mod(a) for a in actions], "display": display})

    def finish_step(self, actions):
        """Returns per bot (reward, terminated, truncated, metrics or None)."""
        reply = self.bridge.recv()
        self.chat = reply.get("chat", [])
        out = []
        for i, raw in enumerate(reply["obs"]):
            prev, self.raw[i] = self.raw[i], raw
            self.prev_action[i] = actions[i]
            self.steps[i] += 1
            task = self.tasks[i]
            parts = task.rewards(prev, raw)
            r = sum(parts.values())
            task.metrics(prev, raw, parts, self.metrics[i])
            self.last_reward[i] = r
            self.returns[i] += r
            term = task.done(raw)
            trunc = bool(self.steps[i] >= task.max_steps)
            out.append((r, term, trunc, dict(self.metrics[i]) if term or trunc else None))
        return out

    def encode(self, i):
        t = self.tasks[i]
        return spec.encode(self.raw[i], t.name, t.goal(self.raw[i]), self.prev_action[i])


def _stack(server):
    obs = [server.encode(i) for i in range(server.n)]
    return {k: np.stack([o[k] for o in obs]) for k in obs[0]}


def _server_worker(conn, port, n_bots, make_task, tick_rate):
    """One process per server: talks to it and turns its replies into arrays, so the
    servers' replies are decoded at the same time instead of one after another."""
    server = BotServer(port, n_bots, make_task, tick_rate)
    conn.send(server.table.hash)
    everyone = list(range(n_bots))
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                server.send_reset(everyone)
                server.finish_reset(everyone)
                conn.send(_stack(server))
            elif cmd == "step":
                server.send_step(data)
                results = server.finish_step(data)
                rewards = np.array([r for r, *_ in results], np.float32)
                dones = np.array([t or u for _, t, u, _ in results])
                infos = [{} for _ in range(n_bots)]
                done_here = [i for i in everyone if dones[i]]
                for i in done_here:
                    _, term, trunc, metrics = results[i]
                    infos[i] = {"terminal_observation": server.encode(i), "metrics": metrics,
                                "TimeLimit.truncated": trunc and not term}
                if done_here:
                    server.send_reset(done_here)
                    server.finish_reset(done_here)
                conn.send((_stack(server), rewards, dones, infos))
            elif cmd == "get_attr":
                conn.send([getattr(t, data, None) for t in server.tasks])
            elif cmd == "close":
                server.bridge.close()
                conn.send(None)
                return
    except (KeyboardInterrupt, EOFError):
        pass


class MultiBotVecEnv(VecEnv):
    """Every bot on every server as one vectorised environment, for Stable-Baselines3. Each
    server gets a worker process; a step goes out to all of them before any reply is read."""

    def __init__(self, ports, bots_per_server, make_task, tick_rate=10_000):
        """make_task must be picklable (a class, or functools.partial of one): workers are processes."""
        ctx = mp.get_context("forkserver")
        self.n_bots = bots_per_server
        self.conns, self.procs = [], []
        for port in ports:
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_server_worker, args=(child, port, bots_per_server, make_task, tick_rate), daemon=True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)
        hashes = {c.recv() for c in self.conns}
        if len(hashes) != 1:
            raise RuntimeError(f"the servers run different game versions (feature tables {hashes})")
        self.table = spec.Table.load(hashes.pop())
        super().__init__(len(ports) * bots_per_server, spec.observation_space(), spec.action_space())
        self.actions = None

    def _gather(self, parts):
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return self._gather([c.recv() for c in self.conns])

    def step_async(self, actions):
        self.actions = np.asarray(actions)
        n = self.n_bots
        for k, c in enumerate(self.conns):
            c.send(("step", self.actions[k * n:(k + 1) * n]))

    def step_wait(self):
        results = [c.recv() for c in self.conns]
        obs = self._gather([r[0] for r in results])
        rewards = np.concatenate([r[1] for r in results])
        dones = np.concatenate([r[2] for r in results])
        infos = [info for r in results for info in r[3]]
        return obs, rewards, dones, infos

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
                c.recv()
            except (OSError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=5)

    def get_attr(self, attr_name, indices=None):
        for c in self.conns:
            c.send(("get_attr", attr_name))
        values = [v for c in self.conns for v in c.recv()]
        if indices is None:
            return values
        return [values[i] for i in ([indices] if isinstance(indices, int) else indices)]

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError("tasks live in the worker processes")

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError("tasks live in the worker processes")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


class MinecraftEnv(gym.Env):
    """One bot on one server (play.py, check_env.py)."""

    metadata = {"render_modes": []}

    def __init__(self, task: Task, port=5555, tick_rate=20):
        self.server = BotServer(port, 1, lambda: task, tick_rate)
        self.bridge = self.server.bridge
        self.observation_space = spec.observation_space()
        self.action_space = spec.action_space()

    task = property(lambda self: self.server.tasks[0])
    table = property(lambda self: self.server.table)
    raw = property(lambda self: self.server.raw[0])
    chat = property(lambda self: self.server.chat)
    steps = property(lambda self: int(self.server.steps[0]))
    episode_return = property(lambda self: float(self.server.returns[0]))

    def set_task(self, task: Task):
        """Switch task mid-episode (play.py does this when told to in chat)."""
        task.table = self.server.table
        self.server.tasks[0] = task

    def reset_time_limit(self):
        self.server.steps[0] = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.server.send_reset([0])
        self.server.finish_reset([0])
        return self.server.encode(0), {}

    def step(self, action):
        self.server.send_step([action])
        r, term, trunc, metrics = self.server.finish_step([np.asarray(action, dtype=np.int64)])[0]
        info = {"metrics": metrics} if metrics is not None else {}
        return self.server.encode(0), r, term, trunc, info

    def close(self):
        self.bridge.close()

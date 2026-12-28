"""Modelo educativo AgroMind. Sin dependencias externas."""

import random
from dataclasses import dataclass, asdict

WEATHER = ("Soleado", "Nublado", "Lluvia ligera", "Lluvia fuerte")
RAIN = (0, 0, 5, 10)
LOSS = (8, 5, 3, 2)
STATES = [
    (f, h, c, s) for f in range(3) for h in range(5) for c in range(4) for s in range(4)
]
INDEX = {s: i for i, s in enumerate(STATES)}


class Environment:
    def __init__(self, seed=0, climates=None):
        self.climates = (
            list(climates)
            if climates is not None
            else random.Random(seed).choices(range(4), weights=(45, 30, 15, 10), k=90)
        )
        if len(self.climates) != 90 or any(c not in range(4) for c in self.climates):
            raise ValueError("Se requieren 90 climas válidos")
        self.day, self.h, self.s = 1, 50, 80
        self.g, self.water, self.total, self.optimal = 0.0, 0, 0.0, 0
        self.done, self.trace = False, []

    def state(self):
        if self.done:
            raise ValueError("Estado terminal sin acciones")
        h = (
            0
            if self.h < 30
            else 1 if self.h < 45 else 2 if self.h <= 75 else 3 if self.h <= 85 else 4
        )
        s = 0 if self.s < 25 else 1 if self.s < 50 else 2 if self.s < 70 else 3
        return ((self.day - 1) // 30, h, self.climates[self.day - 1], s)

    def step(self, action):
        if self.done:
            raise ValueError("La temporada ya terminó")
        if type(action) is not int or action not in range(4):
            raise ValueError("Acción inválida")
        state, day, old_s = self.state(), self.day, self.s
        c = state[2]
        irrigation = action * 5
        self.h = max(0, min(100, self.h + irrigation + RAIN[c] - LOSS[c]))
        optimal = 45 <= self.h <= 75
        acceptable = 30 <= self.h <= 85
        delta = 3 if optimal else 1 if acceptable else -3 if 20 <= self.h <= 95 else -6
        self.s = max(0, min(100, self.s + delta))
        self.g += (
            0
            if self.s == 0
            else (
                2
                if optimal and self.s >= 70
                else 1 if acceptable and self.s >= 40 else 0.2
            )
        )
        self.water += irrigation
        self.optimal += int(optimal)
        rh = 5 if optimal else 2 if acceptable else -3 if 20 <= self.h <= 95 else -8
        rs = 2 if self.s > old_s else -2 if self.s < old_s else 0
        daily = rh + rs - action
        self.done = self.s == 0 or day == 90
        bonus = -30 if self.s == 0 else 20 + 0.5 * self.g if day == 90 else 0
        reward = daily + bonus
        self.total += reward
        self.trace.append(
            dict(
                day=day,
                state=list(state),
                climate=c,
                weather=WEATHER[c],
                action=action,
                irrigation=irrigation,
                humidity=self.h,
                health=self.s,
                growth=self.g,
                water=self.water,
                daily_reward=daily,
                bonus=bonus,
                reward=reward,
                total_reward=self.total,
                terminal=self.done,
            )
        )
        if not self.done:
            self.day += 1
        return None if self.done else self.state(), reward, self.done

    def metrics(self):
        return dict(
            days=len(self.trace),
            reward=self.total,
            growth=self.g,
            health=self.s,
            water=self.water,
            survival=int(self.done and self.s > 0 and self.day == 90),
            optimal_days=self.optimal,
        )


@dataclass
class Config:
    alpha: float = 0.1
    gamma: float = 0.95
    epsilon: float = 1.0
    minimum: float = 0.05
    decay: float = 0.995
    episodes: int = 2000
    agent_seed: int = 42

    def validate(self):
        if not 2000 <= self.episodes <= 100000:
            raise ValueError("Episodios: 2000 a 100000")
        if (
            not 0 < self.alpha <= 1
            or not 0 <= self.gamma <= 1
            or not 0 <= self.minimum <= self.epsilon <= 1
            or not 0 < self.decay <= 1
        ):
            raise ValueError("Hiperparámetros fuera de rango")


class Agent:
    def __init__(self, algorithm="qlearning", config=None):
        if algorithm not in ("qlearning", "sarsa"):
            raise ValueError("Algoritmo inválido")
        self.algorithm, self.config = algorithm, config or Config()
        self.q = [[0.0] * 4 for _ in STATES]
        self.rng = random.Random(self.config.agent_seed)

    def action(self, state, epsilon=0, training=False):
        if training and self.rng.random() < epsilon:
            return self.rng.randrange(4)
        row = self.q[INDEX[tuple(state)]]
        best = max(row)
        options = [a for a, v in enumerate(row) if v == best]
        return self.rng.choice(options) if training else options[0]

    def update(self, state, action, reward, next_state=None, next_action=None):
        row = self.q[INDEX[tuple(state)]]
        future = (
            0
            if next_state is None
            else (
                max(self.q[INDEX[tuple(next_state)]])
                if self.algorithm == "qlearning"
                else self.q[INDEX[tuple(next_state)]][next_action]
            )
        )
        row[action] += self.config.alpha * (
            reward + self.config.gamma * future - row[action]
        )

    def export(self):
        return dict(
            version=1,
            algorithm=self.algorithm,
            config=asdict(self.config),
            state_order=["F", "Hnivel", "C", "Snivel"],
            states=STATES,
            q=self.q,
        )

    @classmethod
    def load(cls, data):
        import math

        if (
            data.get("version") != 1
            or data.get("states") != [list(s) for s in STATES]
            or data.get("state_order") != ["F", "Hnivel", "C", "Snivel"]
        ):
            raise ValueError("Esquema de estados incompatible")
        a = cls(data["algorithm"], Config(**data["config"]))
        a.config.validate()
        q = data["q"]
        if len(q) != 240 or any(
            len(r) != 4
            or any(type(v) not in (float, int) or not math.isfinite(v) for v in r)
            for r in q
        ):
            raise ValueError("Tabla Q inválida")
        a.q = q
        return a


def train(agent, progress=None):
    agent.config.validate()
    cfg = agent.config
    epsilon = cfg.epsilon
    records = []
    for episode in range(cfg.episodes):
        env = Environment(episode)
        state = env.state()
        action = agent.action(state, epsilon, True)
        while True:
            nxt, r, done = env.step(action)
            next_action = None if done else agent.action(nxt, epsilon, True)
            agent.update(state, action, r, nxt, next_action)
            if done:
                break
            state, action = nxt, next_action
        records.append(
            dict(
                algorithm=agent.algorithm,
                configuration=str(asdict(cfg)),
                seed=episode,
                agent_seed=cfg.agent_seed,
                episode=episode + 1,
                epsilon=epsilon,
                **env.metrics()
            )
        )
        epsilon = max(cfg.minimum, epsilon * cfg.decay)
        if progress and ((episode + 1) % 20 == 0 or episode + 1 == cfg.episodes):
            progress(episode + 1, cfg.episodes)
    return records


def choose(name, env, agents, rng):
    if name == "random":
        return rng.randrange(4)
    if name == "fixed":
        return 1
    if name == "threshold":
        return 2 if env.h < 45 else 0
    return agents[name].action(env.state())


def evaluate(agents, start=200000, count=100):
    records = []
    for name in [*agents, "random", "fixed", "threshold"]:
        for seed in range(start, start + count):
            env = Environment(seed)
            rng = random.Random(seed + 300000)
            while not env.done:
                env.step(choose(name, env, agents, rng))
            records.append(dict(agent=name, seed=seed, **env.metrics()))
    return records


def summarize(records):
    result = []
    for name in dict.fromkeys(r["agent"] for r in records):
        rows = [r for r in records if r["agent"] == name]
        result.append(
            dict(
                agent=name,
                **{
                    k: sum(r[k] for r in rows)
                    / len(rows)
                    * (100 if k == "survival" else 1)
                    for k in (
                        "reward",
                        "growth",
                        "health",
                        "water",
                        "survival",
                        "optimal_days",
                    )
                }
            )
        )
    return result

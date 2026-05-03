import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Set, Tuple


@dataclass
class Node:
    idx: int
    x: float
    y: float
    demand: float
    ready: float
    due: float
    service: float


@dataclass
class VRPTWInstance:
    name: str
    vehicle_count: int
    capacity: float
    nodes: List[Node]


@dataclass
class Route:
    customers: List[int]
    load: float
    distance: float
    time: float


@dataclass
class Solution:
    routes: List[Route]
    total_distance: float


def load_solomon(path: str) -> VRPTWInstance:
    lines = [ln.rstrip("\n") for ln in Path(path).read_text(encoding="ascii").splitlines()]
    name = lines[0].strip()

    vehicle_count, capacity = None, None
    data_start = None
    for i, ln in enumerate(lines):
        if ln.strip().startswith("NUMBER"):
            vals = lines[i + 1].split()
            vehicle_count, capacity = int(vals[0]), float(vals[1])
        if ln.strip().startswith("CUST NO."):
            data_start = i + 1
            break
    if vehicle_count is None or capacity is None or data_start is None:
        raise ValueError(f"Invalid Solomon file: {path}")

    nodes: List[Node] = []
    for ln in lines[data_start:]:
        parts = ln.split()
        if len(parts) < 7:
            continue
        nodes.append(
            Node(
                idx=int(parts[0]),
                x=float(parts[1]),
                y=float(parts[2]),
                demand=float(parts[3]),
                ready=float(parts[4]),
                due=float(parts[5]),
                service=float(parts[6]),
            )
        )
    nodes.sort(key=lambda n: n.idx)
    return VRPTWInstance(name=name, vehicle_count=vehicle_count, capacity=capacity, nodes=nodes)


def euclid(a: Node, b: Node) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


class GAVRPTW:
    def __init__(
        self,
        instance: VRPTWInstance,
        population_size: int = 80,
        generations: int = 300,
        crossover_rate: float = 0.9,
        mutation_rate: float = 0.2,
        tournament_k: int = 4,
        seed: int = 42,
    ):
        self.ins = instance
        self.n = len(instance.nodes)
        self.customer_ids = list(range(1, self.n))
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_k = tournament_k
        self.rng = random.Random(seed)

        self.dist = [[0.0] * self.n for _ in range(self.n)]
        for i in range(self.n):
            for j in range(self.n):
                self.dist[i][j] = euclid(instance.nodes[i], instance.nodes[j])

    def _decode(self, perm: List[int]) -> Solution:
        routes: List[Route] = []
        idx = 0
        while idx < len(perm):
            cur = 0
            cur_load = 0.0
            cur_time = 0.0
            distance = 0.0
            route_customers: List[int] = []

            while idx < len(perm):
                nxt = perm[idx]
                c = self.ins.nodes[nxt]
                if cur_load + c.demand > self.ins.capacity:
                    break
                arrival = cur_time + self.dist[cur][nxt]
                start = max(arrival, c.ready)
                if start > c.due:
                    break

                route_customers.append(nxt)
                distance += self.dist[cur][nxt]
                cur_time = start + c.service
                cur_load += c.demand
                cur = nxt
                idx += 1

            distance += self.dist[cur][0]
            routes.append(Route(customers=route_customers, load=cur_load, distance=distance, time=cur_time))

            if not route_customers:
                # Fallback for rare deadlock due to strict sequence.
                # Force single-customer route to keep permutation decodable.
                forced = perm[idx]
                c = self.ins.nodes[forced]
                d1 = self.dist[0][forced]
                start = max(d1, c.ready)
                d2 = self.dist[forced][0]
                routes[-1] = Route(customers=[forced], load=c.demand, distance=d1 + d2, time=start + c.service)
                idx += 1

        return Solution(routes=routes, total_distance=sum(r.distance for r in routes))

    def _fitness(self, perm: List[int]) -> float:
        sol = self._decode(perm)
        # Lexicographic objective (vehicles first, then distance) via large penalty.
        return len(sol.routes) * 1_000_000.0 + sol.total_distance

    def _tournament(self, population: List[List[int]], scores: List[float]) -> List[int]:
        best_idx = None
        for _ in range(self.tournament_k):
            i = self.rng.randrange(len(population))
            if best_idx is None or scores[i] < scores[best_idx]:
                best_idx = i
        return population[best_idx][:]

    def _ox_crossover(self, p1: List[int], p2: List[int]) -> Tuple[List[int], List[int]]:
        n = len(p1)
        a = self.rng.randrange(n)
        b = self.rng.randrange(n)
        if a > b:
            a, b = b, a

        c1 = [-1] * n
        c2 = [-1] * n
        c1[a : b + 1] = p1[a : b + 1]
        c2[a : b + 1] = p2[a : b + 1]

        def fill(child: List[int], donor: List[int]) -> None:
            used = set(x for x in child if x != -1)
            pos = (b + 1) % n
            for x in donor:
                if x in used:
                    continue
                child[pos] = x
                pos = (pos + 1) % n

        fill(c1, p2[b + 1 :] + p2[: b + 1])
        fill(c2, p1[b + 1 :] + p1[: b + 1])
        return c1, c2

    def _mutate(self, chrom: List[int]) -> None:
        n = len(chrom)
        if n < 2:
            return
        i = self.rng.randrange(n)
        j = self.rng.randrange(n)
        chrom[i], chrom[j] = chrom[j], chrom[i]

    def _nearest_neighbor_seed(self) -> List[int]:
        unrouted: Set[int] = set(self.customer_ids)
        seq: List[int] = []

        while unrouted:
            cur = 0
            cur_load = 0.0
            cur_time = 0.0
            while True:
                best = None
                best_d = None
                best_t = None
                for j in unrouted:
                    c = self.ins.nodes[j]
                    if cur_load + c.demand > self.ins.capacity:
                        continue
                    d = self.dist[cur][j]
                    arrival = cur_time + d
                    start = max(arrival, c.ready)
                    if start > c.due:
                        continue
                    if best is None or d < best_d:
                        best = j
                        best_d = d
                        best_t = start + c.service
                if best is None:
                    break
                seq.append(best)
                unrouted.remove(best)
                cur = best
                cur_load += self.ins.nodes[best].demand
                cur_time = best_t
        return seq

    def solve(self) -> Solution:
        population: List[List[int]] = []
        nn_seed = self._nearest_neighbor_seed()
        population.append(nn_seed)

        for _ in range(self.population_size - 1):
            p = self.customer_ids[:]
            self.rng.shuffle(p)
            population.append(p)

        best_perm = None
        best_score = float("inf")

        for _ in range(self.generations):
            scores = [self._fitness(ch) for ch in population]
            gen_best_idx = min(range(len(population)), key=lambda i: scores[i])
            if scores[gen_best_idx] < best_score:
                best_score = scores[gen_best_idx]
                best_perm = population[gen_best_idx][:]

            new_pop: List[List[int]] = [population[gen_best_idx][:]]  # elitism
            while len(new_pop) < self.population_size:
                p1 = self._tournament(population, scores)
                p2 = self._tournament(population, scores)

                if self.rng.random() < self.crossover_rate:
                    c1, c2 = self._ox_crossover(p1, p2)
                else:
                    c1, c2 = p1[:], p2[:]

                if self.rng.random() < self.mutation_rate:
                    self._mutate(c1)
                if self.rng.random() < self.mutation_rate:
                    self._mutate(c2)

                new_pop.append(c1)
                if len(new_pop) < self.population_size:
                    new_pop.append(c2)
            population = new_pop

        return self._decode(best_perm)


def solve_solomon_with_ga(
    instance_path: str,
    population_size: int = 80,
    generations: int = 300,
    crossover_rate: float = 0.9,
    mutation_rate: float = 0.2,
    tournament_k: int = 4,
    seed: int = 42,
) -> Solution:
    ins = load_solomon(instance_path)
    ga = GAVRPTW(
        ins,
        population_size=population_size,
        generations=generations,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
        tournament_k=tournament_k,
        seed=seed,
    )
    return ga.solve()


if __name__ == "__main__":
    test_file = "solomon/25/c101.txt"
    res = solve_solomon_with_ga(test_file, population_size=80, generations=300, seed=1)
    print(f"Instance: {test_file}")
    print(f"GA routes: {len(res.routes)}")
    print(f"GA total distance: {res.total_distance:.2f}")

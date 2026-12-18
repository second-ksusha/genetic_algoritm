import numpy as np
from typing import Tuple


def fitness(individual, dev_time):
    m, n = dev_time.shape
    ind_tasks = np.arange(n)
    ind_time = dev_time[individual, ind_tasks]
    loads = np.bincount(individual, weights=ind_time, minlength=m)
    t_max = np.max(loads)
    fitness_value = 1000000 / t_max
    return fitness_value


def sus(fitness: np.ndarray, n: int, start: float) -> list:
    sum_f = np.sum(fitness)
    d = sum_f / n
    cum_sum = np.cumsum(fitness)
    index = np.arange(n)
    p_i = start + index * d
    res = np.searchsorted(cum_sum, p_i, side="right").tolist()
    return res


def selection(population, fitn, rng, n_parents):
    indices = np.argsort(-fitn)
    sorted_fitn = fitn[indices]
    sorted_population = population[indices]
    d = np.cumsum(sorted_fitn)[-1] / n_parents
    start = rng.uniform(low=0, high=d)
    selected_indices = sus(sorted_fitn, n_parents, start)
    parents = sorted_population[selected_indices]
    rng.shuffle(parents)
    return parents


def k_point_crossover(
    a: np.ndarray,
    b: np.ndarray,
    points: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(a))
    points = np.sort(points)

    counts = np.searchsorted(points, indices, side="left")
    counts = counts % 2
    mask = np.isin(indices, points)
    swap_mask = (counts == 1) & ~mask

    res1 = np.where(swap_mask, b, a)
    res2 = np.where(swap_mask, a, b)
    return res1, res2


def crossover_population(parents, rng, k=2, p_crossover=0.9):
    children = []

    for i in range(0, len(parents) - 1, 2):
        a = parents[i]
        b = parents[i + 1]

        if rng.random() < p_crossover:
            points = rng.choice(np.arange(len(a)), size=min(k, len(a)), replace=False)
            res1, res2 = k_point_crossover(a, b, points)
            children.append(res1)
            children.append(res2)
        else:
            children.append(a.copy())
            children.append(b.copy())

    if len(parents) % 2:
        children.append(parents[-1].copy())

    return np.array(children)


def mutation(children, m, rng, p_mutation=0.3):
    mutated = children.copy()

    if m == 1:
        return mutated

    developers = np.arange(m)
    for i in range(len(mutated)):
        if rng.random() < p_mutation:
            gen = rng.integers(low=0, high=mutated.shape[1])
            current_dev = mutated[i, gen]
            available_devs = developers[developers != current_dev]
            mutated[i, gen] = rng.choice(available_devs)
    return mutated


def next_generation(population, fitn, dev_time, rng, elite_size=2):
    indices = np.argsort(-fitn)
    elite = population[indices[:elite_size]].copy()
    n_parents = population.shape[0] - elite_size
    parents = selection(population, fitn, rng, n_parents)
    children = crossover_population(parents, rng)
    m = dev_time.shape[0]
    mutated = mutation(children, m, rng)
    new_population = np.vstack((elite, mutated))
    return new_population

with open("input.txt", encoding="utf-8") as f:
    n = int(f.readline())
    categories = np.array(list(map(int, f.readline().split()))) - 1
    time = np.array(list(map(float, f.readline().split())))
    m = int(f.readline())
    coefficients = np.array([list(map(float, f.readline().split())) for _ in range(m)])

dev_coef = coefficients[:, categories]
dev_time = dev_coef * time

rng = np.random.default_rng(42)
population_size = 100
generations = 1000
elite_size = 2

population = rng.integers(low=0, high=m, size=(population_size, n))

fitn = np.array([fitness(elem, dev_time) for elem in population])
history = [np.max(fitn)]

for generation in range(generations):
    population = next_generation(population, fitn, dev_time, rng, elite_size)

    fitn = np.array([fitness(elem, dev_time) for elem in population])
    history.append(np.max(fitn))

    if (generation + 1) % 100 == 0:
        print(f"Поколение {generation + 1}: fitness = {history[-1]:.6f}")

best_index = np.argmax(fitn)
best_fitness = fitn[best_index]
best_individual = population[best_index].copy()

with open("output.txt", "w", encoding="utf-8") as f:
    f.write(" ".join(map(str, best_individual + 1)) + "\n")
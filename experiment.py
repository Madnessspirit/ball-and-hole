# Random experiment: how often is each relaxation exact?
#
#     python experiment.py        (about 40 minutes on 4 cores)
#
# Writes results/instances.csv (one line per instance) and results/tables.txt

from multiprocessing import Pool

import numpy as np
import pandas as pd

from relaxations import (grid_optimum, is_rank_one, lifted, relative_gap, shor,
                         true_optimum)

# Where the hole is:
#   concentric  same centre as the ball
#   inside      strictly inside the ball
#   crossing    crosses the unit sphere
#   hard        crossing, and covering the minimiser over the full ball
#   thin        crossing, and Q has one negative eigenvalue, whose
#               eigenvector points roughly to the centre of the hole
FAMILIES = ["concentric", "inside", "crossing", "hard", "thin"]

SMALL_RUN = [(n, family, 200) for n in (2, 3, 4, 5, 6)
             for family in ("concentric", "inside", "crossing", "hard")]
LARGE_RUN = [(n, family, size) for n, size in ((2, 2000), (3, 2000), (4, 2000), (5, 500), (6, 200))
             for family in ("hard", "thin")]

EXACT = 1e-6        # a relaxation is called exact below this relative gap


def random_direction(rng, n):
    v = rng.standard_normal(n)
    return v / np.linalg.norm(v)


def crosses_the_sphere(c, r):
    distance = np.linalg.norm(c)
    return abs(distance - r) < 1 < distance + r


def random_instance(n, family, seed):
    rng = np.random.default_rng([n, FAMILIES.index(family), seed])

    # Q = U diag(eigenvalues) U'
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    if family == "thin":
        eigenvalues = rng.uniform(0.5, 2, n)
        eigenvalues[0] = rng.uniform(-1, -0.05)
    else:
        negative = 1 + seed % n             # 1, 2, ..., n negative eigenvalues in turn
        eigenvalues = rng.uniform(0.1, 1, n)
        eigenvalues[:negative] *= -1
    Q = U @ np.diag(eigenvalues) @ U.T
    Q = (Q + Q.T) / 2

    size_of_q = {"hard": 0.5, "thin": 0.3}.get(family, 1)
    q = rng.uniform(0, size_of_q) * random_direction(rng, n)

    if family == "concentric":
        return Q, q, np.zeros(n), rng.uniform(0.1, 0.9)

    if family == "inside":
        r = rng.uniform(0.1, 0.8)
        return Q, q, rng.uniform(0.05, 0.95 - r) * random_direction(rng, n), r

    if family == "hard":
        _, minimiser = true_optimum(Q, q, np.zeros(n), 0)       # no hole

    while True:
        if family == "crossing":
            r = rng.uniform(0.1, 2)
            c = rng.uniform(0.2, 1.6) * random_direction(rng, n)
        elif family == "hard":
            r = rng.uniform(0.1, 1.2)
            c = minimiser + rng.uniform(0, 0.95) * r * random_direction(rng, n)
        else:
            r = rng.uniform(0.2, 2)
            c = U[:, 0] + 0.3 * rng.standard_normal(n)
            c *= rng.uniform(0.2, 2) / np.linalg.norm(c)
        if crosses_the_sphere(c, r):
            return Q, q, c, r


def run_one(job):
    run, n, family, seed = job
    Q, q, c, r = random_instance(n, family, seed)

    optimum, _ = true_optimum(Q, q, c, r)
    shor_value, shor_matrix = shor(Q, q, c, r)
    lifted_value, lifted_matrix = lifted(Q, q, c, r)

    return {
        "run": run, "n": n, "family": family, "seed": seed, "r": r,
        "negative eigenvalues": (np.linalg.eigvalsh(Q) < 0).sum(),
        "optimum": optimum,
        "grid": grid_optimum(Q, q, c, r) if n == 2 else None,
        "shor": shor_value,
        "lifted": lifted_value,
        "shor gap": relative_gap(optimum, shor_value),
        "lifted gap": relative_gap(optimum, lifted_value),
        "shor rank one": is_rank_one(shor_matrix),
        "lifted rank one": is_rank_one(lifted_matrix),
    }


def write_tables(data):
    data["shor exact"] = data["shor gap"] < EXACT
    data["lifted exact"] = data["lifted gap"] < EXACT
    small, large = data[data.run == "small"], data[data.run == "large"]

    share = 100 * small.groupby(["n", "family"])[["shor exact", "lifted exact"]].mean()
    share = share.unstack("family").swaplevel(axis=1)[FAMILIES[:4]]

    failures = large.groupby(["n", "family"]).agg(
        instances=("seed", "size"),
        shor_fails=("shor exact", lambda exact: (~exact).sum()),
        lifted_fails=("lifted exact", lambda exact: (~exact).sum()),
        largest_lifted_gap=("lifted gap", "max"))

    failed = data[~data["lifted exact"]]
    hard = small[small.family == "hard"]
    grid_error = (data["grid"] - data["optimum"]).dropna()

    with open("results/tables.txt", "w") as out:
        def section(title, content):
            out.write(f"{title}\n\n{content}\n\n\n")

        section("Table 1. Share of exact instances (%), 200 instances per cell", share.round(1).to_string())
        section("Table 2. Larger run on crossing holes", failures.to_string())
        section("All failures of the lifted relaxation",
                failed[["run", "n", "family", "seed", "r", "negative eigenvalues", "lifted gap"]].to_string(index=False))
        section("Checks", "\n".join([
            f"instances: {len(data)} (small run {len(small)}, large run {len(large)})",
            f"n = 2, grid minus Gurobi: between {grid_error.min():.1e} and {grid_error.max():.1e}",
            f"most negative gap (should be about 0): {data[['shor gap', 'lifted gap']].min().min():.1e}",
            f"exact value but matrix not rank one, small run: Shor {(small['shor exact'] & ~small['shor rank one']).sum()}, "
            f"lifted {(small['lifted exact'] & ~small['lifted rank one']).sum()}",
            f"Shor exact on the hard family: {100 * hard['shor exact'].mean():.0f}%",
            f"lifted failures: {len(failed)}, with one negative eigenvalue: {(failed['negative eigenvalues'] == 1).sum()}, "
            f"with r >= 1: {(failed.r >= 1).sum()}",
        ]))


if __name__ == "__main__":
    jobs = [(run, n, family, seed)
            for run, plan, first_seed in (("small", SMALL_RUN, 0), ("large", LARGE_RUN, 1000))
            for n, family, size in plan
            for seed in range(first_seed, first_seed + size)]
    rows = []
    with Pool() as pool:
        for row in pool.imap(run_one, jobs):
            rows.append(row)
            if len(rows) % 500 == 0:
                print(len(rows), "instances done out of", len(jobs), flush=True)
    data = pd.DataFrame(rows)
    data.to_csv("results/instances.csv", index=False)
    write_tables(data)
    print(open("results/tables.txt").read())

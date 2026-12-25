# Minimise a quadratic over the unit ball with a round hole removed:
#
#     minimise    x'Qx + 2q'x
#     subject to  ||x|| <= 1   and   ||x - c|| >= r
#
# This file contains the two relaxations and the true optimum.
#
# Needs: pip install numpy pandas matplotlib cvxpy clarabel gurobipy
# (the free licence that comes with gurobipy is enough here)

import cvxpy as cp
import gurobipy as gp
import numpy as np


def shor(Q, q, c, r):
    """Shor relaxation. Returns its value and the matrix [[1, x'], [x, X]]."""
    n = len(q)
    Y = cp.Variable((n + 1, n + 1), PSD=True)
    x, X = Y[1:, 0], Y[1:, 1:]

    constraints = [
        Y[0, 0] == 1,
        cp.trace(X) <= 1,                               # ||x|| <= 1
        cp.trace(X) - 2 * c @ x + c @ c >= r**2,        # ||x - c|| >= r
    ]
    return solve(Q, q, x, X, constraints, Y)


def lifted(Q, q, c, r):
    """Burer's lifted relaxation, as written in Kilinc-Karzan & Sun
    (arXiv:2407.14992), equation (3). Returns its value and the matrix Z.

    Z stands for ww' with w = (x, t, 1) and t = ||x||^2.
    The paper has one vector d per ball, with d'w = r^2 - ||x - c||^2 >= 0.
    For the hole the inequality is reversed, so I use -d instead of d.
    """
    n = len(q)
    I, zero = np.eye(n), np.zeros((n, 1))
    Qhat = np.block([[-2 * I, zero, zero],
                     [zero.T, 0, 1],
                     [zero.T, 1, 0]])
    P = np.block([[2 * I, zero, zero],
                  [zero.T, 1, -1],
                  [zero.T, 1, 1]])
    d_ball = np.concatenate([np.zeros(n), [-1, 1]])
    d_hole = -np.concatenate([2 * c, [-1, r**2 - c @ c]])

    Z = cp.Variable((n + 2, n + 2), PSD=True)
    x, X = Z[:n, n + 1], Z[:n, :n]

    constraints = [
        Z[n + 1, n + 1] == 1,
        cp.trace(Qhat @ Z) == 0,                        # t = ||x||^2
        in_second_order_cone(P @ Z @ d_ball),
        in_second_order_cone(P @ Z @ d_hole),
        d_ball @ Z @ d_hole >= 0,
    ]
    return solve(Q, q, x, X, constraints, Z)


def in_second_order_cone(v):
    """||(v_1, ..., v_{k-1})|| <= v_k"""
    return cp.SOC(v[-1], v[:-1])


def solve(Q, q, x, X, constraints, matrix):
    objective = cp.Minimize(cp.trace(Q @ X) + 2 * q @ x)
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.CLARABEL)
    if problem.status != "optimal":
        print("warning, solver status:", problem.status)
    return problem.value, matrix.value


def true_optimum(Q, q, c, r):
    """Global optimum of the nonconvex problem, with Gurobi."""
    with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as model:
        x = model.addMVar(len(q), lb=-1, ub=1)
        model.setObjective(x @ Q @ x + 2 * q @ x)
        model.addConstr(x @ x <= 1)
        model.addConstr(x @ x - 2 * c @ x + c @ c >= r**2)
        model.Params.NonConvex = 2
        model.Params.MIPGap = 1e-7
        model.Params.MIPGapAbs = 1e-7
        model.Params.FeasibilityTol = 1e-9
        model.Params.Threads = 1
        model.Params.SoftMemLimit = 3       # GB
        model.optimize()
        if model.Status != gp.GRB.OPTIMAL:
            print("warning, Gurobi did not prove optimality")
        return model.ObjVal, x.X


def grid_optimum(Q, q, c, r):
    """Brute force for n = 2, to check Gurobi: a fine grid of the square,
    plus many points on the two circles."""
    side = np.linspace(-1, 1, 1001)
    square = np.array(np.meshgrid(side, side)).reshape(2, -1).T
    angle = np.linspace(0, 2 * np.pi, 100_001)
    circle = np.column_stack([np.cos(angle), np.sin(angle)])

    points = np.vstack([square, circle, c + r * circle])
    in_ball = (points**2).sum(axis=1) <= 1 + 1e-12
    out_of_hole = ((points - c)**2).sum(axis=1) >= r**2 - 1e-12
    points = points[in_ball & out_of_hole]

    return ((points @ Q) * points + 2 * points * q).sum(axis=1).min()


def relative_gap(optimum, relaxation):
    return (optimum - relaxation) / max(1, abs(optimum))


def is_rank_one(matrix):
    eigenvalues = np.linalg.eigvalsh(matrix)
    return eigenvalues[-2] < 1e-6 * eigenvalues[-1]

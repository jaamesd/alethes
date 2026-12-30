"""The short cuts of scene/tie.py's solve give what the long way gives.   .venv-scene/bin/python tests/test_tie.py"""
import ast
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize._numdiff import approx_derivative, group_columns
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation as Ro

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(0)
bad = 0


def check(what, ok):
    global bad
    bad += not ok
    print("ok  " if ok else "BAD ", what)


O, n, points = 12, 9, 40  # instants of twelve unknowns, then points, then a few that everything shares
a0 = O * n + 3 * points
nx = a0 + 5
names = dict(np=np, csr_matrix=csr_matrix, cho_factor=cho_factor, cho_solve=cho_solve, O=O, n=n, a0=a0, nx=nx)
with open(os.path.join(HERE, "scene", "tie.py")) as f:
    tree = ast.parse(f.read())
wanted = [q for q in tree.body if isinstance(q, ast.FunctionDef) and q.name in ("unturned", "slopes", "stepped")]
exec(compile(ast.Module(wanted, []), "tie.py", "exec"), names)

v, y = rng.normal(size=(500, 3)) * np.logspace(-9, 0.3, 500)[:, None], rng.normal(size=(500, 3))
v[0] = 0
check("a place seen after a turn, from none to half round", np.abs(names["unturned"](v, y) - Ro.from_rotvec(v).inv().apply(y)).max() < 1e-13)

who = np.c_[rng.integers(0, n, 600), rng.integers(0, points, 600)]
S = np.zeros((600, nx), np.int8)
for r, (i, p) in enumerate(who):
    S[r, O * i : O * i + O], S[r, O * n + 3 * p : O * n + 3 * p + 3], S[r, a0:] = 1, 1, 1
S = csr_matrix(S)
S.sort_indices()
weights = csr_matrix((rng.normal(size=S.nnz), S.indices, S.indptr), shape=S.shape)
gr = group_columns(S)
names.update(S=S, gr=gr, res=lambda x: np.sin(weights @ x) + 0.1 * (weights @ x) ** 2, AT_ONCE=ThreadPoolExecutor(4))
names.update(ROW=np.repeat(np.arange(600), np.diff(S.indptr)), BY=[np.flatnonzero(gr[S.indices] == g) for g in range(gr.max() + 1)])
x = rng.normal(size=nx)
e = names["res"](x)
J = names["slopes"](x, e)
check("the slopes are scipy's", abs(J - approx_derivative(names["res"], x, method="2-point", f0=e, sparsity=(S, gr))).max() < 1e-12)

H, b = (J.T @ J).tocsr(), rng.normal(size=nx)
more = 1e-3 * np.maximum(H.diagonal(), 1e-9) + 1e-4
whole = np.linalg.solve(H.toarray() + np.diag(more), b)
got = names["stepped"](H, b, more)
check("the points solved for one by one: the same step", np.abs(got - whole).max() < 1e-8 * np.abs(whole).max())
unseen = who[:, 1] == 7  # a point no picture shows has nothing but its own hold
J = csr_matrix(J.toarray() * ~unseen[:, None])
H = (J.T @ J).tocsr()
got, whole = names["stepped"](H, b, more), np.linalg.solve(H.toarray() + np.diag(more), b)
check("also with a point no picture shows", np.abs(got - whole).max() < 1e-8 * np.abs(whole).max())
assert not bad

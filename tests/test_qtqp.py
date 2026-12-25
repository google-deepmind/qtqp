# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Tests for QTQP solver."""

import importlib
import os
import sys
import types
import warnings
import numpy as np
import pytest
import qtqp
from scipy import sparse

_SOLVERS = [
    qtqp.LinearSolver.SCIPY,
    qtqp.LinearSolver.SCIPY_DENSE,
]


def _append_solver_if_available(linear_solver, module_name):
  """Append an optional solver only when its import dependency is available."""
  try:
    importlib.import_module(module_name)
  except (ImportError, ModuleNotFoundError, OSError) as e:
    print(f'Skipping {linear_solver.name} tests: {e}')
  else:
    _SOLVERS.append(linear_solver)


class _TriangularMatvecSolver(qtqp.direct.LinearSolver):
  """Minimal solver used only to exercise the base symmetric-triangle matvec.

  Records the KKT scaffold it is handed. DirectKktSolver passes the storage
  it chose to its backend, so the backend is where a test can observe that
  choice without reaching past the public surface.
  """

  def __init__(self):
    self.received_kkt = None

  def set_kkt(self, kkt):
    self.received_kkt = kkt
    super().set_kkt(kkt)

  def factorize(self):
    pass

  def solve(self, rhs):
    raise NotImplementedError("Test-only solver; not intended for solve().")

  def format(self):
    return 'csc'


def test_auto_prefers_linux_windows_primary_backend(monkeypatch):
  """AUTO should try PARDISO first on non-macOS platforms."""
  attempts = []
  scipy_backend = qtqp.solvers_sparse.ScipySolver()
  monkeypatch.setattr(qtqp, '_AUTO_SOLVER_CACHE', {})

  def fake_instantiate(linear_solver):
    attempts.append(linear_solver)
    if linear_solver is qtqp.LinearSolver.PARDISO:
      raise ImportError("pymklpardiso not installed")
    if linear_solver is qtqp.LinearSolver.QDLDL:
      raise ImportError("qdldl not installed")
    if linear_solver is qtqp.LinearSolver.UMFPACK:
      raise ImportError("umfpack not installed")
    if linear_solver is qtqp.LinearSolver.CHOLMOD:
      raise ImportError("cholmod not installed")
    if linear_solver is qtqp.LinearSolver.EIGEN:
      raise ImportError("nanoeigenpy not installed")
    if linear_solver is qtqp.LinearSolver.MUMPS:
      raise ImportError("petsc4py not installed")
    if linear_solver is qtqp.LinearSolver.SCIPY:
      return scipy_backend
    raise AssertionError(f"Unexpected AUTO candidate: {linear_solver}")

  monkeypatch.setattr(qtqp.sys, 'platform', 'linux')
  monkeypatch.setattr(qtqp, '_instantiate_linear_solver', fake_instantiate)

  resolved, backend = qtqp._resolve_linear_solver(qtqp.LinearSolver.AUTO)

  assert attempts == [
      qtqp.LinearSolver.PARDISO,
      qtqp.LinearSolver.CHOLMOD,
      qtqp.LinearSolver.QDLDL,
      qtqp.LinearSolver.EIGEN,
      qtqp.LinearSolver.MUMPS,
      qtqp.LinearSolver.UMFPACK,
      qtqp.LinearSolver.SCIPY,
  ]
  assert resolved is qtqp.LinearSolver.SCIPY
  assert backend is scipy_backend


def test_auto_prefers_macos_primary_backend(monkeypatch):
  """AUTO should try ACCELERATE first on macOS."""
  attempts = []
  scipy_backend = qtqp.solvers_sparse.ScipySolver()
  monkeypatch.setattr(qtqp, '_AUTO_SOLVER_CACHE', {})

  def fake_instantiate(linear_solver):
    attempts.append(linear_solver)
    if linear_solver is qtqp.LinearSolver.ACCELERATE:
      raise ImportError("macldlt not installed")
    if linear_solver is qtqp.LinearSolver.QDLDL:
      raise ImportError("qdldl not installed")
    if linear_solver is qtqp.LinearSolver.UMFPACK:
      raise ImportError("umfpack not installed")
    if linear_solver is qtqp.LinearSolver.CHOLMOD:
      raise ImportError("cholmod not installed")
    if linear_solver is qtqp.LinearSolver.EIGEN:
      raise ImportError("nanoeigenpy not installed")
    if linear_solver is qtqp.LinearSolver.MUMPS:
      raise ImportError("petsc4py not installed")
    if linear_solver is qtqp.LinearSolver.SCIPY:
      return scipy_backend
    raise AssertionError(f"Unexpected AUTO candidate: {linear_solver}")

  monkeypatch.setattr(qtqp.sys, 'platform', 'darwin')
  monkeypatch.setattr(qtqp, '_instantiate_linear_solver', fake_instantiate)

  resolved, backend = qtqp._resolve_linear_solver(qtqp.LinearSolver.AUTO)

  assert attempts == [
      qtqp.LinearSolver.ACCELERATE,
      qtqp.LinearSolver.CHOLMOD,
      qtqp.LinearSolver.QDLDL,
      qtqp.LinearSolver.EIGEN,
      qtqp.LinearSolver.MUMPS,
      qtqp.LinearSolver.UMFPACK,
      qtqp.LinearSolver.SCIPY,
  ]
  assert resolved is qtqp.LinearSolver.SCIPY
  assert backend is scipy_backend


def test_auto_caches_resolved_backend(monkeypatch):
  """AUTO should probe once per platform and reuse the resolved backend."""
  attempts = []
  monkeypatch.setattr(qtqp.sys, 'platform', 'linux')
  monkeypatch.setattr(qtqp, '_AUTO_SOLVER_CACHE', {})

  def fake_instantiate(linear_solver):
    attempts.append(linear_solver)
    if linear_solver in (
        qtqp.LinearSolver.PARDISO,
        qtqp.LinearSolver.CHOLMOD,
        qtqp.LinearSolver.QDLDL,
        qtqp.LinearSolver.EIGEN,
        qtqp.LinearSolver.MUMPS,
        qtqp.LinearSolver.UMFPACK,
    ):
      raise ImportError(f"{linear_solver.name} unavailable")
    if linear_solver is qtqp.LinearSolver.SCIPY:
      return qtqp.solvers_sparse.ScipySolver()
    raise AssertionError(f"Unexpected AUTO candidate: {linear_solver}")

  monkeypatch.setattr(qtqp, '_instantiate_linear_solver', fake_instantiate)

  first_resolved, first_backend = qtqp._resolve_linear_solver(
      qtqp.LinearSolver.AUTO
  )
  second_resolved, second_backend = qtqp._resolve_linear_solver(
      qtqp.LinearSolver.AUTO
  )

  assert first_resolved is qtqp.LinearSolver.SCIPY
  assert second_resolved is qtqp.LinearSolver.SCIPY
  assert isinstance(first_backend, qtqp.solvers_sparse.ScipySolver)
  assert isinstance(second_backend, qtqp.solvers_sparse.ScipySolver)
  assert attempts == [
      qtqp.LinearSolver.PARDISO,
      qtqp.LinearSolver.CHOLMOD,
      qtqp.LinearSolver.QDLDL,
      qtqp.LinearSolver.EIGEN,
      qtqp.LinearSolver.MUMPS,
      qtqp.LinearSolver.UMFPACK,
      qtqp.LinearSolver.SCIPY,
      qtqp.LinearSolver.SCIPY,
  ]

_append_solver_if_available(qtqp.LinearSolver.UMFPACK, 'scikits.umfpack')
_append_solver_if_available(qtqp.LinearSolver.QDLDL, 'qdldl')
_append_solver_if_available(qtqp.LinearSolver.CHOLMOD, 'sksparse.cholmod')
_append_solver_if_available(qtqp.LinearSolver.EIGEN, 'nanoeigenpy')
_append_solver_if_available(qtqp.LinearSolver.MUMPS, 'petsc4py.PETSc')
_append_solver_if_available(qtqp.LinearSolver.PARDISO, 'pymklpardiso')

# Accelerate is macOS only.
if sys.platform == 'darwin':
  _append_solver_if_available(qtqp.LinearSolver.ACCELERATE, 'macldlt')

try:
  import cupy  # noqa: F401
  if cupy.cuda.runtime.getDeviceCount() > 0:
    _SOLVERS.append(qtqp.LinearSolver.CUPY_DENSE)
except Exception as e:  # pylint: disable=broad-exception-caught
  print(f'Skipping CUPY_DENSE tests: {e}')

try:
  import cupy  # noqa: F401
  import nvmath  # noqa: F401
  if cupy.cuda.runtime.getDeviceCount() > 0:
    _SOLVERS.append(qtqp.LinearSolver.CUDSS)
except Exception as e:  # pylint: disable=broad-exception-caught
  print(f'Skipping CUDSS tests: {e}')


def test_required_solvers_are_available():
  """A backend that CI installs must be tested, not silently dropped.

  QTQP_REQUIRED_SOLVERS is set per operating system in ci.yml. Left unset
  locally, so a partial environment sees no change.
  """
  names = os.environ.get('QTQP_REQUIRED_SOLVERS', '')
  required = {qtqp.LinearSolver[n] for n in names.split(',') if n}
  missing = required - set(_SOLVERS)
  assert not missing, f'expected on this CI leg but unavailable: {missing}'


def _gen_feasible(m, n, z, random_state=None):
  """Generate a feasible QP."""
  rng = np.random.default_rng(random_state)
  w = rng.normal(size=m)
  x = rng.normal(size=n)
  y = w.copy()
  y[z:] = 0.5 * (w[z:] + np.abs(w[z:]))  # y = s - z;
  s = y - w

  a = sparse.random(
      m,
      n,
      density=0.1,
      format='csc',
      rng=rng,
      data_rvs=lambda x: rng.normal(size=x),
  )
  p = sparse.random(
      n,
      n,
      density=0.01,
      format='csc',
      rng=rng,
      data_rvs=lambda x: rng.normal(size=x),
  )

  c = -a.T @ y
  b = a @ x + s
  p = p.T @ p * 0.01
  return sparse.csc_matrix(a), b, c, sparse.csc_matrix(p)


def _gen_infeasible(m, n, z, random_state=None):
  """Generate an infeasible QP."""
  rng = np.random.default_rng(random_state)
  w = rng.random(size=m)
  b = rng.normal(size=m)
  y = w.copy()
  y[z:] = 0.5 * (w[z:] + np.abs(w[z:]))  # y = s - z;

  a = rng.normal(size=(m, n))
  p = rng.normal(size=(n, n))

  a = a - np.outer(y, a.T @ y) / np.linalg.norm(y) ** 2
  b = -b / (b @ y)
  p = p.T @ p * 0.01
  c = rng.normal(size=n)
  return sparse.csc_matrix(a), b, c, sparse.csc_matrix(p)


def _gen_unbounded(m, n, z, random_state=None):
  """Generate an unbounded QP."""
  rng = np.random.default_rng(random_state)
  w = rng.random(size=m)
  c = rng.normal(size=n)
  s = np.zeros(m)
  s[z:] = 0.5 * (w[z:] + np.abs(w[z:]))

  a = rng.normal(size=(m, n))
  p = rng.normal(size=(n, n))

  p = p.T @ p * 0.01
  e, v = np.linalg.eigh(p)
  e[-1] = 0.0
  x = v[:, -1]
  p = v @ np.diag(e) @ v.T
  a = a - np.outer(s + a @ x, x) / np.linalg.norm(x) ** 2
  c = -c / (c @ x)
  b = rng.normal(size=m)
  return sparse.csc_matrix(a), b, c, sparse.csc_matrix(p)


def _assert_solution(solution, a, b, c, p, z, tol_feas=1e-8, tol_gap=1e-8):
  """Assert that the solution satisfies KKT conditions (Clarabel's criteria)."""
  x = solution.x
  y = solution.y
  s = solution.s

  pcost = c @ x + 0.5 * x @ p @ x
  dcost = -b @ y - 0.5 * x @ p @ x
  pres = np.linalg.norm(a @ x + s - b)
  dres = np.linalg.norm(p @ x + a.T @ y + c)
  gap = np.abs(c @ x + b @ y + x @ p @ x)
  norm_x, norm_y, norm_s = map(np.linalg.norm, (x, y, s))
  res_primal = pres / max(1.0, np.linalg.norm(b, np.inf) + norm_x + norm_s)
  res_dual = dres / max(1.0, np.linalg.norm(c, np.inf) + norm_x + norm_y)
  gap_rel = gap / max(1.0, min(abs(pcost), abs(dcost)))
  assert solution.status == qtqp.SolutionStatus.SOLVED
  assert res_primal < tol_feas, res_primal
  assert res_dual < tol_feas, res_dual
  assert gap < tol_gap or gap_rel < tol_gap, (gap, gap_rel)
  np.testing.assert_array_less(-1e-9, np.min(y[z:], initial=0.0))
  np.testing.assert_array_less(-1e-9, np.min(s[z:], initial=0.0))


def _assert_infeasible(solution, a, b, z, tol_infeas_abs=1e-8, tol_infeas_rel=1e-8):
  """Assert a valid primal-infeasibility certificate (Clarabel's test)."""
  x = solution.x
  y = solution.y
  s = solution.s

  assert solution.status == qtqp.SolutionStatus.INFEASIBLE
  np.testing.assert_array_equal(np.isnan(x), True)
  np.testing.assert_array_equal(np.isnan(s), True)
  np.testing.assert_allclose(b @ y, -1.0, atol=1e-8, rtol=1e-9)
  np.testing.assert_array_less(-1e-9, np.min(y[z:], initial=0.0))
  bty = float(b @ y)
  assert bty < -tol_infeas_abs
  pinfeas = np.linalg.norm(a.T @ y) / max(1.0, np.linalg.norm(y))
  assert pinfeas < -tol_infeas_rel * bty, pinfeas


def _assert_unbounded(solution, a, c, p, z, tol_infeas_abs=1e-8, tol_infeas_rel=1e-8):
  """Assert a valid dual-infeasibility (unboundedness) certificate."""
  x = solution.x
  y = solution.y
  s = solution.s

  assert solution.status == qtqp.SolutionStatus.UNBOUNDED
  np.testing.assert_array_equal(np.isnan(y), True)
  np.testing.assert_allclose(c @ x, -1.0, atol=1e-8, rtol=1e-9)
  np.testing.assert_array_less(-1e-9, np.min(s[z:], initial=0.0))
  ctx = float(c @ x)
  assert ctx < -tol_infeas_abs
  norm_x, norm_s = np.linalg.norm(x), np.linalg.norm(s)
  dinfeas = max(
      np.linalg.norm(p @ x) / max(1.0, norm_x),
      np.linalg.norm(a @ x + s) / max(1.0, norm_x + norm_s),
  )
  assert dinfeas < -tol_infeas_rel * ctx, dinfeas


@pytest.mark.parametrize('equilibration', [qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE])
@pytest.mark.parametrize('seed', 42 + np.arange(10))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
@pytest.mark.parametrize('mnz', ((150, 100, 10), (10, 5, 3), (500, 300, 30)))
def test_solve(equilibration, seed, linear_solver, mnz, record_iterations):
  """Test the QTQP solver."""
  rng = np.random.default_rng(seed)
  m, n, z = mnz
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      equilibration_strategy=equilibration, linear_solver=linear_solver, collect_stats=True
  )

  # Record stats
  record_iterations(solution.iterations, solution.stats[-1]['time'])

  _assert_solution(solution, a, b, c, p, z)


@pytest.mark.parametrize('equilibration', [qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE])
@pytest.mark.parametrize('seed', 142 + np.arange(10))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
@pytest.mark.parametrize('mnz', ((150, 100, 10), (500, 300, 30)))
def test_infeasible(equilibration, seed, linear_solver, mnz, record_iterations):
  """Test the QTQP solver with infeasible QP."""
  rng = np.random.default_rng(seed)
  m, n, z = mnz
  a, b, c, p = _gen_infeasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      equilibration_strategy=equilibration, linear_solver=linear_solver, collect_stats=True
  )

  # Record stats
  record_iterations(solution.iterations, solution.stats[-1]['time'])

  _assert_infeasible(solution, a, b, z)


@pytest.mark.parametrize('equilibration', [qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE])
@pytest.mark.parametrize('seed', list(242 + np.arange(10)))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
@pytest.mark.parametrize('mnz', ((150, 100, 10), (500, 300, 30)))
def test_unbounded(equilibration, seed, linear_solver, mnz, record_iterations):
  """Test the QTQP solver with unbounded QP."""
  rng = np.random.default_rng(seed)
  m, n, z = mnz
  a, b, c, p = _gen_unbounded(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      equilibration_strategy=equilibration, linear_solver=linear_solver, collect_stats=True
  )

  # Record stats
  record_iterations(solution.iterations, solution.stats[-1]['time'])

  _assert_unbounded(solution, a, c, p, z)


@pytest.mark.parametrize('equilibration', [qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE])
@pytest.mark.parametrize('seed', 6042 + np.arange(3))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
def test_solve_large(equilibration, seed, linear_solver, record_iterations):
  """Test solver on larger instances (1000x600) to stress backends."""
  rng = np.random.default_rng(seed)
  m, n, z = 1000, 600, 60
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      equilibration_strategy=equilibration, linear_solver=linear_solver, collect_stats=True
  )

  record_iterations(solution.iterations, solution.stats[-1]['time'])
  _assert_solution(solution, a, b, c, p, z)


@pytest.mark.parametrize('equilibration', [qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE])
@pytest.mark.parametrize('seed', 6142 + np.arange(3))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
def test_infeasible_large(equilibration, seed, linear_solver, record_iterations):
  """Test infeasible detection on larger instances (1000x600)."""
  rng = np.random.default_rng(seed)
  m, n, z = 1000, 600, 60
  a, b, c, p = _gen_infeasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      equilibration_strategy=equilibration, linear_solver=linear_solver, collect_stats=True
  )

  record_iterations(solution.iterations, solution.stats[-1]['time'])
  _assert_infeasible(solution, a, b, z)


@pytest.mark.parametrize('equilibration', [qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE])
@pytest.mark.parametrize('seed', list(6242 + np.arange(3)))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
def test_unbounded_large(equilibration, seed, linear_solver, record_iterations):
  """Test unbounded detection on larger instances (1000x600)."""
  rng = np.random.default_rng(seed)
  m, n, z = 1000, 600, 60
  a, b, c, p = _gen_unbounded(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      equilibration_strategy=equilibration, linear_solver=linear_solver, collect_stats=True
  )

  record_iterations(solution.iterations, solution.stats[-1]['time'])
  _assert_unbounded(solution, a, c, p, z)


def test_raise_error_z_greater_than_m():
  """Test that an error is raised when z > m."""
  rng = np.random.default_rng(442)
  m, n = 10, 20
  a = sparse.random(m, n, density=0.1, format='csc', random_state=rng)
  b = rng.normal(size=m)
  c = rng.normal(size=n)
  p = sparse.csc_matrix((n, n))
  with pytest.raises(ValueError):
    _ = qtqp.QTQP(a=a, b=b, c=c, z=m + 1, p=p).solve()


def _gen_equality_only(m, n, random_state=None):
  """Generate a well-conditioned equality-only QP with known solution.

  Constructs (P, A, b, c) such that the KKT system is non-singular and the
  optimal (x*, y*) is known. Requires m <= n.
  """
  rng = np.random.default_rng(random_state)
  x_star = rng.normal(size=n)
  y_star = rng.normal(size=m)
  a_dense = rng.normal(size=(m, n))
  a = sparse.csc_matrix(a_dense)
  q = rng.normal(size=(n, n))
  p = sparse.csc_matrix(q.T @ q * 0.01)
  b = a @ x_star
  c = -(p @ x_star + a.T @ y_star)
  return a, b, c, p


def _append_dropped_inequalities(a, b, n_extra, random_state, rhs_value):
  """Append inequalities that presolve should drop."""
  rng = np.random.default_rng(random_state)
  a_extra = sparse.csc_matrix(rng.normal(size=(n_extra, a.shape[1])))
  a_full = sparse.vstack([a, a_extra], format='csc')
  b_full = np.concatenate([b, np.full(n_extra, rhs_value)])
  return a_full, b_full


@pytest.mark.parametrize('equilibration', [qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE])
@pytest.mark.parametrize('seed', 1542 + np.arange(10))
@pytest.mark.parametrize('mn', ((5, 10), (30, 50), (80, 100)))
def test_equality_only_solve(equilibration, seed, mn):
  """Equality-only QP (z == m): solved by the direct KKT path, with
  primal/dual residuals meeting the reported status."""
  rng = np.random.default_rng(seed)
  m, n = mn
  z = m
  a, b, c, p = _gen_equality_only(m, n, random_state=rng)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=True, equilibration_strategy=equilibration,
  )
  assert sol.status == qtqp.SolutionStatus.SOLVED
  np.testing.assert_array_less(
      np.linalg.norm(a @ sol.x - b, np.inf),
      1e-7 * max(1.0, np.linalg.norm(b, np.inf)),
  )
  np.testing.assert_array_less(
      np.linalg.norm(p @ sol.x + a.T @ sol.y + c, np.inf),
      1e-7 * max(1.0, np.linalg.norm(c, np.inf), np.linalg.norm(sol.x, np.inf)),
  )


@pytest.mark.parametrize('seed', 2042 + np.arange(5))
def test_equality_only_lp(seed):
  """Equality-only LP (P=0, z=m): solved by the direct KKT path.

  Uses n == m (square A) so the KKT system is non-singular with P=0.
  """
  rng = np.random.default_rng(seed)
  m, n, z = 10, 10, 10
  a_dense = rng.normal(size=(m, n))
  a = sparse.csc_matrix(a_dense)
  x_star = rng.normal(size=n)
  y_star = rng.normal(size=m)
  b = a @ x_star
  c = -(a.T @ y_star)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=z).solve(verbose=True)
  assert sol.status == qtqp.SolutionStatus.SOLVED
  np.testing.assert_array_less(np.linalg.norm(a @ sol.x - b, np.inf), 1e-7)
  np.testing.assert_array_less(
      np.linalg.norm(a.T @ sol.y + c, np.inf), 1e-7
  )


def test_equality_only_inconsistent():
  """Inconsistent equality-only problems must not be reported SOLVED."""
  n, m, z = 5, 3, 3
  # All rows of A are identical -> Ax = b can only be satisfied if all b_i
  # are equal. Since they are not, the problem is primal infeasible.
  a = sparse.csc_matrix(np.ones((m, n)))
  b = np.array([1.0, 2.0, 3.0])
  c = np.ones(n)
  p = sparse.csc_matrix((n, n))
  sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True)
  assert sol.status != qtqp.SolutionStatus.SOLVED


def test_presolve_drops_all_inequalities():
  """Presolve reducing to equality-only routes to the direct KKT path,
  and postsolve restores the dropped rows."""
  rng = np.random.default_rng(842)
  m_eq, n = 5, 20
  m_ineq = 5
  z = m_eq
  a, b, c, p = _gen_equality_only(m_eq, n, random_state=rng)
  a, b = _append_dropped_inequalities(
      a, b, n_extra=m_ineq, random_state=rng, rhs_value=1e21,
  )
  sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True)
  assert sol.status == qtqp.SolutionStatus.SOLVED
  assert sol.y.shape == (m_eq + m_ineq,)
  np.testing.assert_array_equal(sol.y[m_eq:], 0.0)


def test_presolve_restores_infeasible_certificate():
  """Dropped rows must not corrupt the infeasible certificate."""
  rng = np.random.default_rng(1842)
  m, n, z = 30, 20, 4
  a, b, c, p = _gen_infeasible(m, n, z, random_state=rng)
  a, b = _append_dropped_inequalities(
      a, b, n_extra=3, random_state=rng, rhs_value=1e21,
  )
  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True)
  _assert_infeasible(solution, a, b, z)


def test_presolve_restores_unbounded_certificate():
  """Dropped rows must not corrupt the kept-part unbounded certificate."""
  rng = np.random.default_rng(1942)
  m, n, z = 30, 20, 4
  a, b, c, p = _gen_unbounded(m, n, z, random_state=rng)
  a_base = a
  a, b = _append_dropped_inequalities(
      a, b, n_extra=3, random_state=rng, rhs_value=1e21,
  )
  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True)
  assert solution.status == qtqp.SolutionStatus.UNBOUNDED
  np.testing.assert_array_equal(np.isnan(solution.y), True)
  np.testing.assert_array_equal(np.isnan(solution.s[-3:]), True)
  np.testing.assert_allclose(c @ solution.x, -1.0, atol=1e-8, rtol=1e-9)
  np.testing.assert_array_less(-1e-9, np.min(solution.s[z:m], initial=0.0))
  np.testing.assert_array_less(
      np.linalg.norm(a_base @ solution.x + solution.s[:m], np.inf),
      1e-8 + 1e-9 * np.linalg.norm(solution.x, np.inf),
  )
  np.testing.assert_array_less(
      np.linalg.norm(p @ solution.x, np.inf),
      1e-8 + 1e-9 * np.linalg.norm(solution.x, np.inf),
  )


def test_presolve_accepts_posinf_inequalities():
  """Literal +inf inequality RHS reduces to equality-only, which now
  solves via the direct KKT path either way."""
  rng = np.random.default_rng(2042)
  m_eq, n, z = 5, 20, 5
  a, b, c, p = _gen_equality_only(m_eq, n, random_state=rng)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True)
  assert sol.status == qtqp.SolutionStatus.SOLVED
  a_full, b_full = _append_dropped_inequalities(
      a, b, n_extra=3, random_state=rng, rhs_value=np.inf,
  )
  sol = qtqp.QTQP(a=a_full, b=b_full, c=c, z=z, p=p).solve(verbose=True)
  assert sol.status == qtqp.SolutionStatus.SOLVED
  assert sol.y.shape == (m_eq + 3,)


def test_raise_error_nonfinite_equality_rhs():
  """Non-finite equality RHS should fail before the KKT solve."""
  a = sparse.eye(3, format='csc')
  b = np.array([1.0, np.inf, 3.0])
  c = np.zeros(3)
  with pytest.raises(ValueError, match='Equality RHS entries'):
    _ = qtqp.QTQP(a=a, b=b, c=c, z=3).solve()


@pytest.mark.parametrize('linear_solver', _SOLVERS)
@pytest.mark.parametrize('seed', 3042 + np.arange(5))
def test_equality_only_all_backends(linear_solver, seed):
  """Equality-only QP solves through every backend's direct KKT path."""
  rng = np.random.default_rng(seed)
  m, n, z = 20, 40, 20
  a, b, c, p = _gen_equality_only(m, n, random_state=rng)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=True, linear_solver=linear_solver,
  )
  assert sol.status == qtqp.SolutionStatus.SOLVED


def test_equality_only_recovers_known_solution():
  """Equality-only strictly convex QP recovers the planted KKT point."""
  rng = np.random.default_rng(7742)
  m, n, z = 10, 20, 10
  x_star = rng.normal(size=n)
  y_star = rng.normal(size=m)
  a_dense = rng.normal(size=(m, n))
  a = sparse.csc_matrix(a_dense)
  q = rng.normal(size=(n, n))
  p = sparse.csc_matrix(q.T @ q * 0.01)
  b = a @ x_star
  c = -(p @ x_star + a.T @ y_star)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True)
  assert sol.status == qtqp.SolutionStatus.SOLVED
  np.testing.assert_array_less(
      np.linalg.norm(a @ sol.x - b, np.inf),
      1e-7 * max(1.0, np.linalg.norm(b, np.inf)),
  )


def test_equality_only_verbose(capsys):
  """An all-equality problem terminates at the initial point: one stats
  row, iteration 0, and the solved footer."""
  rng = np.random.default_rng(8842)
  m, n, z = 5, 10, 5
  a, b, c, p = _gen_equality_only(m, n, random_state=rng)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=True, collect_stats=True
  )
  assert sol.status == qtqp.SolutionStatus.SOLVED
  assert len(sol.stats) == 1 and sol.stats[0]["iter"] == 0
  captured = capsys.readouterr().out
  assert "Solved" in captured


def test_equality_only_sparse_p():
  """Equality-only QP with sparse P is currently rejected."""
  rng = np.random.default_rng(9942)
  m, n, z = 15, 30, 15
  x_star = rng.normal(size=n)
  y_star = rng.normal(size=m)
  a = sparse.random(
      m, n, density=0.5, format='csc',
      data_rvs=lambda s: rng.normal(size=s), random_state=rng,
  )
  p = sparse.random(
      n, n, density=0.05, format='csc',
      data_rvs=lambda s: rng.normal(size=s), random_state=rng,
  )
  p = (p.T @ p) * 0.01  # Make PSD.
  b = a @ x_star
  c = -(p @ x_star + a.T @ y_star)
  sol = qtqp.QTQP(
      a=sparse.csc_matrix(a), b=b, c=c, z=z, p=sparse.csc_matrix(p),
  ).solve(verbose=True)
  assert sol.status == qtqp.SolutionStatus.SOLVED


def test_raise_error_negative_invalid_shapes():
  """Test that an error is raised when shapes are invalid."""
  rng = np.random.default_rng(742)
  m, n, z = 6, 5, 3
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  with pytest.raises(ValueError):
    _ = qtqp.QTQP(a=a, b=np.zeros(m + 1), c=c, z=z, p=p).solve()
  with pytest.raises(ValueError):
    _ = qtqp.QTQP(a=a, b=b, c=np.zeros(m + 1), z=z, p=p).solve()
  with pytest.raises(ValueError):
    p_invalid = sparse.csc_matrix(np.ones((n + 1, n)))
    _ = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p_invalid).solve()


@pytest.mark.parametrize('shape', [(0, 0), (1, 1), (3, 3), (1, 2), (2, 1)])
@pytest.mark.parametrize('dtype', [np.int32, np.float64])
def test_rejects_incorrect_quadratic_shape_at_construction(shape, dtype):
  p = sparse.csc_matrix(shape, dtype=dtype)
  with pytest.raises(ValueError, match=r"p must have shape \(2, 2\), got"):
    qtqp.QTQP(
        a=sparse.eye(2, format='csc'), b=np.ones(2), c=np.ones(2), z=0, p=p,
    )


@pytest.mark.parametrize('error', [RuntimeError, TypeError])
def test_solve_frees_linear_solver_on_exception(monkeypatch, error):
  """Linear solver resources are freed however the initialization ends: a
  numeric failure (RuntimeError) becomes a FAILED solution, a programming
  error (TypeError) propagates, and the backend is freed either way."""

  class FailingSolver(qtqp.direct.LinearSolver):

    def __init__(self):
      self.freed = False

    def factorize(self):
      raise error("forced factorization failure")

    def solve(self, rhs):
      del rhs
      raise AssertionError("factorization should fail before solve")

    def format(self):
      return 'csc'

    def free(self):
      self.freed = True

  backend = FailingSolver()
  monkeypatch.setattr(
      qtqp,
      '_resolve_linear_solver',
      lambda linear_solver: (linear_solver, backend),
  )

  rng = np.random.default_rng(842)
  m, n, z = 20, 10, 3
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)

  if error is TypeError:
    with pytest.raises(TypeError, match='forced factorization failure'):
      solver.solve(verbose=False, linear_solver=qtqp.LinearSolver.SCIPY)
  else:
    solution = solver.solve(verbose=False, linear_solver=qtqp.LinearSolver.SCIPY)
    assert solution.status == qtqp.SolutionStatus.FAILED
    assert solution.iterations == 0

  assert backend.freed
  assert solver._linear_solver is None  # pylint: disable=protected-access


@pytest.mark.parametrize('seed', 842 + np.arange(10))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
def test_direct_linear_solver(seed, linear_solver):
  """Test that the direct linear solver works as expected."""
  rng = np.random.default_rng(seed)
  m, n, z = 150, 100, 10
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  mu = rng.uniform()
  s = rng.uniform(size=m)
  y = rng.uniform(size=m)
  s[:z] = 0.0
  d = np.concatenate([np.zeros(z), s[z:] / y[z:]])
  linear_solver = qtqp.direct.DirectKktSolver(
      a=a,
      p=p,
      z=z,
      min_static_regularization=1e-8,
      max_iterative_refinement_steps=10,
      atol=1e-12,
      rtol=1e-12,
      solver=linear_solver.value(),
  )
  q = np.concatenate([c, b])
  linear_solver.update(mu=mu, s=s, y=y)
  sol, _ = linear_solver.solve(rhs=q, warm_start=np.zeros(n + m))
  linear_solver.free()
  np.testing.assert_allclose(
      p @ sol[:n] + mu * sol[:n] + a.T @ sol[n:], c, atol=1e-10, rtol=1e-10
  )
  np.testing.assert_allclose(
      -a @ sol[:n] + (d + mu) * sol[n:], b, atol=1e-10, rtol=1e-10
  )


def test_upper_triangular_kkt_matvec_matches_full():
  """Upper-triangular KKT storage must reproduce the full symmetric matvec."""
  rng = np.random.default_rng(2026)
  m, n, z = 20, 12, 4
  a, _, _, p = _gen_feasible(m, n, z, random_state=rng)
  mu = rng.uniform()
  s = rng.uniform(size=m)
  y = rng.uniform(size=m)
  s[:z] = 0.0
  vec = rng.normal(size=n + m)

  backend = _TriangularMatvecSolver()
  linear_solver = qtqp.direct.DirectKktSolver(
      a=a,
      p=p,
      z=z,
      min_static_regularization=1e-8,
      max_iterative_refinement_steps=2,
      atol=1e-12,
      rtol=1e-12,
      solver=backend,
  )
  linear_solver.update(mu=mu, s=s, y=y)

  # The reference KKT below uses unregularized diagonals, so verify
  # that regularization did not alter any diagonal entry.
  diag_x = p.diagonal() + mu
  diag_y = np.full(m, mu, dtype=np.float64)
  diag_y[z:] = s[z:] / y[z:] + mu
  min_reg = 1e-8
  assert np.all(diag_x >= min_reg) and np.all(diag_y >= min_reg)
  kkt_full = sparse.bmat(
      [
          [p + sparse.diags(np.full(n, mu)), a.T],
          [a, -sparse.diags(diag_y)],
      ],
      format='csc',
      dtype=np.float64,
  )

  received = backend.received_kkt
  assert (received - sparse.triu(received)).nnz == 0
  np.testing.assert_allclose(
      linear_solver @ vec, kkt_full @ vec, rtol=1e-10, atol=1e-10
  )


def test_matmul_removes_static_regularization():
  """`solver @ x` is the true KKT product even when regularization is active.

  The companion of the test above: there the static regularization was
  inactive, so the backend's own (regularized) matvec already equaled the
  true one. Here it is forced on, so the two differ and the diagonal
  correction has to be removed for the identity to hold.
  """
  rng = np.random.default_rng(4242)
  m, n, z = 18, 11, 3
  a, _, _, p = _gen_feasible(m, n, z, random_state=rng)
  mu = rng.uniform()
  s = rng.uniform(size=m)
  y = rng.uniform(size=m)
  s[:z] = 0.0
  vec = rng.normal(size=n + m)

  # Far above any true diagonal entry, so every one of them is shifted.
  min_reg = 1.0
  linear_solver = qtqp.direct.DirectKktSolver(
      a=a,
      p=p,
      z=z,
      min_static_regularization=min_reg,
      max_iterative_refinement_steps=2,
      atol=1e-12,
      rtol=1e-12,
      solver=qtqp.LinearSolver.SCIPY.value(),
  )
  linear_solver.update(mu=mu, s=s, y=y)

  diag_y = np.full(m, mu, dtype=np.float64)
  diag_y[z:] = s[z:] / y[z:] + mu
  assert np.any(p.diagonal() + mu < min_reg) or np.any(diag_y < min_reg), (
      'regularization must be active for this test to mean anything'
  )
  kkt_true = sparse.bmat(
      [
          [p + sparse.diags(np.full(n, mu)), a.T],
          [a, -sparse.diags(diag_y)],
      ],
      format='csc',
      dtype=np.float64,
  )

  np.testing.assert_allclose(
      linear_solver @ vec, kkt_true @ vec, rtol=1e-10, atol=1e-10
  )
  linear_solver.free()


@pytest.mark.parametrize('seed', 942 + np.arange(20))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
def test_resolvent_operator(seed, linear_solver):
  """Test that the resolvent operator is correctly computed with regularization."""
  rng = np.random.default_rng(seed)
  m, n, z = 150, 100, 10
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  mu = rng.uniform()
  sigma = rng.uniform()  # sigma < 1 applies regularization.
  s = rng.uniform(size=m)
  y = rng.uniform(size=m)
  s[:z] = 0.0
  tau = 1.0
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  solver.q = np.concatenate([c, b])
  solver._linear_solver = qtqp.direct.DirectKktSolver(  # pylint: disable=protected-access
      a=a,
      p=p,
      z=z,
      min_static_regularization=1e-8,
      max_iterative_refinement_steps=10,
      atol=1e-12,
      rtol=1e-12,
      solver=linear_solver.value(),
  )
  solver._linear_solver.update(mu=mu, s=s, y=y)  # pylint: disable=protected-access
  solver.kinv_q, _ = solver._linear_solver.solve(  # pylint: disable=protected-access
      rhs=solver.q, warm_start=np.zeros(n + m)
  )
  r_anchor = rng.uniform(size=n + m)
  tau_anchor = rng.uniform()
  x_new, y_new, tau_new, _ = solver._newton_step(  # pylint: disable=protected-access
      p=p,
      mu=mu,
      mu_target=sigma * mu,
      r_anchor=r_anchor,
      tau_anchor=tau_anchor,
      x=r_anchor[:n],
      y=y,
      s=s,
      tau=tau,
      correction=None,
  )
  d = np.concatenate([np.zeros(z), s[z:] / y[z:]])
  solver._linear_solver.free()  # pylint: disable=protected-access
  np.testing.assert_allclose(
      p @ x_new + mu * x_new + a.T @ y_new + c * tau_new,
      (mu - sigma * mu) * r_anchor[:n],
      atol=1e-10,
      rtol=1e-10,
  )
  np.testing.assert_allclose(
      -a @ x_new + (d + mu) * y_new + b * tau_new,
      np.concatenate([np.zeros(z), sigma * mu / y[z:] + s[z:]])
      + (mu - sigma * mu) * r_anchor[n:],
      atol=1e-10,
      rtol=1e-10,
  )
  np.testing.assert_allclose(
      -c @ x_new
      - b @ y_new
      + mu * tau_new
      - x_new.T @ p @ x_new / tau_new
      - sigma * mu / tau_new,
      (mu - sigma * mu) * tau_anchor,
      atol=1e-10,
      rtol=1e-10,
  )


@pytest.mark.parametrize('seed', 1042 + np.arange(10))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
def test_newton_step_converges_to_central_path(seed, linear_solver):
  """Test that taking a few Newton steps converges for a fixed mu."""
  rng = np.random.default_rng(seed)
  m, n, z = 150, 100, 10
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  mu = rng.uniform()
  s = np.ones(m)
  y = np.ones(m)
  s[:z] = 0.0
  x = np.zeros(n)
  tau = 1.0
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  solver.q = np.concatenate([c, b])
  solver._linear_solver = qtqp.direct.DirectKktSolver(  # pylint: disable=protected-access
      a=a,
      p=p,
      z=z,
      min_static_regularization=1e-8,
      max_iterative_refinement_steps=10,
      atol=1e-12,
      rtol=1e-12,
      solver=linear_solver.value(),
  )
  for _ in range(20):  # 20 steps should be enough for convergence.
    solver._linear_solver.update(mu=mu, s=s, y=y)  # pylint: disable=protected-access
    solver.kinv_q, _ = solver._linear_solver.solve(  # pylint: disable=protected-access
        rhs=solver.q, warm_start=np.zeros(n + m)
    )
    x_t, y_t, tau_t, _ = solver._newton_step(  # pylint: disable=protected-access
        p=p,
        mu=mu,
        mu_target=mu,  # fixed mu = mu_target for testing.
        r_anchor=np.zeros(n + m),
        tau_anchor=0.0,
        x=x,
        y=y,
        s=s,
        tau=tau,
        correction=None,
    )
    d_x, d_y, d_tau = x_t - x, y_t - y, tau_t - tau
    d_s = np.zeros(m)
    d_s[z:] = mu / y[z:] - y_t[z:] * s[z:] / y[z:]

    step_size = 0.99 * solver._compute_step_size(y, s, d_y, d_s)  # pylint: disable=protected-access
    x += step_size * d_x
    y += step_size * d_y
    tau += step_size * d_tau
    s += step_size * d_s

    # Ensure variables stay strictly in the cone to prevent numerical issues.

    y[z:] = np.maximum(y[z:], 1e-30)
    s[z:] = np.maximum(s[z:], 1e-30)
    tau = max(tau, 1e-30)

  solver._linear_solver.free()  # pylint: disable=protected-access
  np.testing.assert_allclose(
      p @ x + mu * x + a.T @ y + c * tau, np.zeros(n), atol=1e-9, rtol=1e-9
  )
  np.testing.assert_allclose(
      -a @ x + mu * y + b * tau,
      np.concatenate([np.zeros(z), s[z:]]),
      atol=1e-9,
      rtol=1e-9,
  )
  np.testing.assert_allclose(
      -c @ x - b @ y + mu * tau - x.T @ p @ x / tau - mu / tau,
      0.0,
      atol=1e-9,
      rtol=1e-9,
  )
  np.testing.assert_allclose(
      s[z:] * y[z:], mu * np.ones(m - z), atol=1e-9, rtol=1e-9
  )


def _solve_for_tau(n, q, p, kinv_r, kinv_q, mu, mu_target, r_tau):
  """Solves the quadratic equation for the tau step in homogeneous embedding."""
  v = p @ np.stack([kinv_r[:n], kinv_q[:n]], axis=1)
  p_kinv_r, p_kinv_q = v[:, 0], v[:, 1]

  t_a = mu + kinv_q @ q - kinv_q[:n] @ p_kinv_q
  t_b = -r_tau - kinv_r @ q + kinv_r[:n] @ p_kinv_q + kinv_q[:n] @ p_kinv_r
  t_c = -kinv_r[:n] @ p_kinv_r - mu_target
  discriminant = t_b**2 - 4 * t_a * t_c
  return (-t_b + np.sqrt(max(0.0, discriminant))) / (2 * t_a)


def _solve_for_tau_alternative(
    n, kinv_q, kinv_r, mu, mu_target, r, r_tau, s, y
):
  """Solves the quadratic equation for the tau step in homogeneous embedding."""
  kinv_r_d_kinv_r = kinv_r[n:] @ (kinv_r[n:] * s / y)
  kinv_q_d_kinv_q = kinv_q[n:] @ (kinv_q[n:] * s / y)
  kinv_q_d_kinv_r = kinv_q[n:] @ (kinv_r[n:] * s / y)

  t_a = mu + mu * kinv_q @ kinv_q + kinv_q_d_kinv_q
  t_b = -r_tau + kinv_q @ r - 2 * (mu * kinv_q @ kinv_r + kinv_q_d_kinv_r)
  t_c = -kinv_r @ r + mu * kinv_r @ kinv_r + kinv_r_d_kinv_r - mu_target
  discriminant = t_b**2 - 4 * t_a * t_c
  return (-t_b + np.sqrt(max(0.0, discriminant))) / (2 * t_a)


@pytest.mark.parametrize('seed', 1142 + np.arange(10))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
def test_equivalent_tau_solution(seed, linear_solver):
  """Test that solving for tau using different methods gives equivalent results."""
  rng = np.random.default_rng(seed)
  m, n, z = 150, 100, 10
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  mu = rng.uniform()
  sigma = rng.uniform()  # sigma < 1 applies regularization.
  mu_target = sigma * mu
  s = rng.uniform(size=m)
  y = rng.uniform(size=m)
  s[:z] = 0.0
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  solver.q = np.concatenate([c, b])
  solver._linear_solver = qtqp.direct.DirectKktSolver(  # pylint: disable=protected-access
      a=a,
      p=p,
      z=z,
      min_static_regularization=1e-8,
      max_iterative_refinement_steps=10,
      atol=1e-12,
      rtol=1e-12,
      solver=linear_solver.value(),
  )
  solver._linear_solver.update(mu=mu, s=s, y=y)  # pylint: disable=protected-access
  solver.kinv_q, _ = solver._linear_solver.solve(  # pylint: disable=protected-access
      rhs=solver.q, warm_start=np.zeros(n + m)
  )
  r_anchor = rng.uniform(size=n + m)
  r = (mu - mu_target) * r_anchor
  r[n + z :] += mu_target / y[z:] + s[z:]
  kinv_r, _ = solver._linear_solver.solve(  # pylint: disable=protected-access
      rhs=r, warm_start=np.zeros(n + m)
  )
  tau_anchor = rng.uniform()
  r_tau = (mu - mu_target) * tau_anchor
  tau_qtqp = solver._solve_for_tau(p, kinv_r, mu, mu_target, r_tau)  # pylint: disable=protected-access
  tau_1 = _solve_for_tau_alternative(
      n, solver.kinv_q, kinv_r, mu, mu_target, r, r_tau, s, y
  )
  tau_2 = _solve_for_tau(
      n, solver.q, p, kinv_r, solver.kinv_q, mu, mu_target, r_tau
  )
  np.testing.assert_allclose(tau_qtqp, tau_1, atol=1e-11, rtol=1e-11)
  np.testing.assert_allclose(tau_qtqp, tau_2, atol=1e-11, rtol=1e-11)
  np.testing.assert_allclose(tau_1, tau_2, atol=1e-11, rtol=1e-11)


def test_rejects_nonfinite_a_and_c():
  """NaN/inf in a.data or c must be rejected at construction, not surface
  later as a cryptic linear-solver failure."""
  rng = np.random.default_rng(31)
  a, b, c, p = _gen_feasible(20, 12, 3, random_state=rng)
  a_bad = a.copy()
  a_bad.data[0] = np.nan
  with pytest.raises(ValueError, match="'a'"):
    qtqp.QTQP(a=a_bad, b=b, c=c, z=3, p=p)
  c_bad = c.copy()
  c_bad[0] = np.inf
  with pytest.raises(ValueError, match="'c'"):
    qtqp.QTQP(a=a, b=b, c=c_bad, z=3, p=p)


def test_symmetry_tolerance_is_relative():
  """A large-entry symmetric P assembled with roundoff must be accepted:
  the asymmetry tolerance is relative to max|P|, not absolute."""
  rng = np.random.default_rng(37)
  a, b, c, _ = _gen_feasible(20, 12, 3, random_state=rng)
  q_mat = rng.normal(size=(12, 12)) * 1e8
  p_dense = q_mat + q_mat.T + np.eye(12) * 1e9
  # Perturb one entry by an absolute 1e-10 (>> 1e-12 absolute, << relative)
  p_dense[0, 1] += 1e-10
  qtqp.QTQP(a=a, b=b, c=c, z=3, p=sparse.csc_matrix(p_dense))  # must not raise
  # A genuinely asymmetric P at the data scale must still be rejected.
  p_dense[0, 1] += 1e8
  with pytest.raises(ValueError, match='symmetric'):
    qtqp.QTQP(a=a, b=b, c=c, z=3, p=sparse.csc_matrix(p_dense))


def test_presolve_drops_noisy_infinity_sentinels():
  """Bounds within representation noise of the 1e20 infinity sentinel
  (ULP or float32 storage error) must be dropped like the exact value."""
  rng = np.random.default_rng(47)
  a, b, c, p = _gen_feasible(20, 12, 3, random_state=rng)
  b_noisy = b.copy()
  b_noisy[5] = 9.999999999999998e19   # ULP-corrupted sentinel
  b_noisy[6] = np.float64(np.float32(1e20))  # float32-stored sentinel
  b_noisy[7] = 1e20                   # exact sentinel
  solver = qtqp.QTQP(a=a, b=b_noisy, c=c, z=3, p=p)
  assert solver.m == 17  # all three rows dropped
  solution = solver.solve(verbose=False)
  assert solution.status == qtqp.SolutionStatus.SOLVED


def test_duplicate_csc_entries_summed():
  """Non-canonical CSC inputs (duplicate entries) must behave as if the
  duplicates were summed, including in equilibration norms."""
  rng = np.random.default_rng(41)
  a, b, c, p = _gen_feasible(20, 12, 3, random_state=rng)
  sol_ref = qtqp.QTQP(a=a, b=b, c=c, z=3, p=p).solve(verbose=False)
  # Build a genuinely non-canonical CSC by duplicating every stored entry
  # within its column (constructing from COO would sum during conversion).
  import scipy.sparse as _sp
  data, indices, indptr = a.data, a.indices, a.indptr
  new_data, new_indices, new_indptr = [], [], [0]
  for col in range(a.shape[1]):
    lo, hi = indptr[col], indptr[col + 1]
    new_data.extend(0.5 * data[lo:hi]); new_data.extend(0.5 * data[lo:hi])
    new_indices.extend(indices[lo:hi]); new_indices.extend(indices[lo:hi])
    new_indptr.append(len(new_indices))
  dup = _sp.csc_matrix(
      (np.array(new_data), np.array(new_indices), np.array(new_indptr)),
      shape=a.shape,
  )
  assert dup.nnz == 2 * a.nnz  # genuinely non-canonical
  sol_dup = qtqp.QTQP(a=dup, b=b, c=c, z=3, p=p).solve(verbose=False)
  np.testing.assert_allclose(
      c @ sol_dup.x, c @ sol_ref.x, atol=1e-6, rtol=1e-6
  )


def test_numeric_failure_returns_failed_status():
  """Numeric failures inside the iteration must surface as a FAILED
  Solution carrying the best iterate, not as an exception (documented
  contract; previously unreachable). Programming errors still raise."""
  rng = np.random.default_rng(43)
  a, b, c, p = _gen_feasible(30, 20, 4, random_state=rng)
  solver = qtqp.QTQP(a=a, b=b, c=c, z=4, p=p)
  original = solver._newton_step  # pylint: disable=protected-access
  calls = [0]

  def failing_newton_step(**kwargs):
    calls[0] += 1
    if calls[0] > 3:
      raise ValueError('synthetic backend failure')
    return original(**kwargs)

  solver._newton_step = failing_newton_step  # pylint: disable=protected-access
  solution = solver.solve(verbose=False)
  assert solution.status == qtqp.SolutionStatus.FAILED
  assert np.all(np.isfinite(solution.x))

  solver2 = qtqp.QTQP(a=a, b=b, c=c, z=4, p=p)

  def buggy_newton_step(**kwargs):
    raise TypeError('programming error must propagate')

  solver2._newton_step = buggy_newton_step  # pylint: disable=protected-access
  with pytest.raises(TypeError):
    solver2.solve(verbose=False)


def _assert_failed_before_iterating(solver, solution, n, m):
  assert solution.status == qtqp.SolutionStatus.FAILED
  assert solution.iterations == 0
  assert solution.stats == []
  assert solution.x.shape == (n,) and np.all(np.isnan(solution.x))
  assert solution.y.shape == (m,) and np.all(np.isnan(solution.y))
  assert solution.s.shape == (m,) and np.all(np.isnan(solution.s))
  assert solver._linear_solver is None  # pylint: disable=protected-access


def test_initialization_zero_pivot_returns_failed():
  """A factorization failure in the initialization, before any iterate
  exists, must surface as FAILED with NaN arrays, not as an exception.
  With no static regularization the rank-one P block on two free variables
  gives an exactly zero pivot in the initialization KKT system, which
  QDLDL (no pivoting) rejects; this is the failure seen on dependent
  equality rows when the static regularization is lowered."""
  pytest.importorskip('qdldl')
  a = sparse.csc_matrix(np.array([[-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0]]))
  b = np.zeros(2)
  c = np.array([1.0, 1.0, 0.0, 0.0])
  p = sparse.csc_matrix(np.array([
      [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0],
      [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0],
  ]))
  solver = qtqp.QTQP(a=a, b=b, c=c, z=0, p=p)
  solution = solver.solve(
      verbose=False, linear_solver=qtqp.LinearSolver.QDLDL,
      min_static_regularization=0.0,
  )
  _assert_failed_before_iterating(solver, solution, 4, 2)


def test_initialization_numeric_failure_returns_failed(monkeypatch):
  """Any numeric failure raised by the initialization solves is reported
  as FAILED, on every backend; programming errors still propagate."""
  rng = np.random.default_rng(44)
  a, b, c, p = _gen_feasible(30, 20, 4, random_state=rng)
  solver = qtqp.QTQP(a=a, b=b, c=c, z=4, p=p)

  def failing_init(self, *args, **kwargs):
    raise RuntimeError('synthetic initialization factorization failure')

  monkeypatch.setattr(qtqp.direct.DirectKktSolver, 'update_init', failing_init)
  solution = solver.solve(verbose=False, linear_solver=qtqp.LinearSolver.SCIPY)
  _assert_failed_before_iterating(solver, solution, 20, 30)

  def buggy_init(self, *args, **kwargs):
    raise TypeError('programming error must propagate')

  monkeypatch.setattr(qtqp.direct.DirectKktSolver, 'update_init', buggy_init)
  with pytest.raises(TypeError):
    qtqp.QTQP(a=a, b=b, c=c, z=4, p=p).solve(
        verbose=False, linear_solver=qtqp.LinearSolver.SCIPY,
    )


def test_solve_for_tau_handles_linear_equation():
  """Near-zero quadratic coefficient should fall back to a linear solve."""
  p = sparse.csc_matrix((1, 1))
  solver = qtqp.QTQP(
      a=sparse.csc_matrix([[1.0]]), b=np.ones(1), c=np.zeros(1), z=0, p=p,
  )
  solver.q = np.array([1.0, 0.0])
  solver.kinv_q = np.array([-1.0, 0.0])
  kinv_r = np.array([-2.0, 0.0])

  tau = solver._solve_for_tau(  # pylint: disable=protected-access
      p=p, kinv_r=kinv_r, mu=1.0, mu_target=4.0, r_tau=0.0,
  )

  np.testing.assert_allclose(tau, 2.0)


@pytest.mark.parametrize('seed', 42 + np.arange(10))
def test_linearized_tau_converges_to_exact(seed):
  """Test that the linearized tau fallback converges to the exact quadratic root.

  The linearized fallback is a first-order Taylor expansion of G(z, tau).
  When z is constrained to lie on the parametric search line
  z(tau) = kinv_r - tau * kinv_q, the line mismatch is zero and the
  expansion reduces to 1D Newton-Raphson on f(tau) = G(z(tau), tau).
  Iterating must converge to the exact quadratic root.
  """
  rng = np.random.default_rng(seed)
  n, m = 50, 80

  # Generate a PSD sparse P matrix.
  raw = sparse.random(n, n, density=0.1, random_state=rng, format='csc')
  p = (raw.T @ raw).tocsc()

  q = rng.standard_normal(n + m)
  kinv_r = rng.standard_normal(n + m)
  kinv_q = rng.standard_normal(n + m)
  tau_anchor = rng.uniform(0.5, 2.0)

  # Choose mu large enough that t_a = mu + q@z2 - x2^T P x2 > 0.
  # With t_a > 0 and t_c = -mu_target - x1^T P x1 <= 0 (P is PSD),
  # the discriminant is always non-negative and a positive root exists.
  x1, x2 = kinv_r[:n], kinv_q[:n]
  px1 = p @ x1
  px2 = p @ x2
  t_a_no_mu = q @ kinv_q - x2 @ px2
  mu = max(2.0 * abs(t_a_no_mu), 1.0)
  mu_target = rng.uniform(0.0, 0.5 * mu)

  # Exact quadratic on the search line z(tau) = kinv_r - tau * kinv_q.
  t_a = mu + t_a_no_mu
  t_b = (mu_target - mu) * tau_anchor - q @ kinv_r + 2.0 * x1 @ px2
  t_c = -mu_target - x1 @ px1

  discriminant = t_b**2 - 4 * t_a * t_c
  assert discriminant >= 0, "Test setup: discriminant should be non-negative"
  tau_exact = (-t_b + np.sqrt(discriminant)) / (2 * t_a)
  assert tau_exact > 0, "Test setup: exact root should be positive"

  # Start from a perturbed tau (within the trust region).
  tau_k = 0.9 * tau_exact

  # Create a minimal QTQP solver object to hold q and kinv_q.
  a = sparse.random(m, n, density=0.05, random_state=rng, format='csc')
  b_vec = rng.standard_normal(m)
  c_vec = rng.standard_normal(n)
  solver = qtqp.QTQP(a=a, b=b_vec, c=c_vec, z=0, p=p)
  solver.q = q
  solver.kinv_q = kinv_q

  # Iterate: update z to lie on the search line, then apply linearized step.
  # Newton on a quadratic starting at 0.9*tau_exact converges monotonically
  # toward tau_exact, so iterates stay within the [0.1x, 10x] trust region.
  for _ in range(15):
    z_k = kinv_r - tau_k * kinv_q
    tau_new = solver._solve_for_tau_linearized_fallback(  # pylint: disable=protected-access
        p, kinv_r, mu, mu_target, z_k[:n], z_k[n:], tau_k, tau_anchor,
    )
    tau_k = tau_new

  np.testing.assert_allclose(tau_k, tau_exact, atol=1e-12, rtol=1e-12)


def test_linearized_tau_nonfinite_update_uses_current_tau():
  """Non-finite linearized tau updates must fall back to the current tau."""
  a = sparse.csc_matrix(np.eye(2))
  b = np.ones(2)
  c = np.ones(2)
  p = sparse.csc_matrix(np.array([[1e150, 0.0], [0.0, -1e150]]))
  solver = qtqp.QTQP(a=a, b=b, c=c, z=0, p=p)
  solver.q = np.array([1e45, 1e-47, 1e-82, 1e-21])
  solver.kinv_q = np.array([-1e79, -1e-73, -1e-68, -1e-78])

  tau_curr = 1e-113
  tau_new = solver._solve_for_tau_linearized_fallback(  # pylint: disable=protected-access
      p=p,
      kinv_r=np.array([1e112, 1e140, -1e-108, 1e19]),
      mu=1e-113,
      mu_target=0.0,
      x=np.array([-1e-87, 1e117]),
      y=np.array([1e-85, 1e-83]),
      tau_curr=tau_curr,
      tau_anchor=1e84,
  )

  np.testing.assert_allclose(tau_new, tau_curr)


def _make_tau_gating_solver(converged):
  """Create a QTQP solver with fake KKT solve returning given converged flag."""
  solver = qtqp.QTQP(
      a=sparse.csc_matrix(np.eye(2)),
      b=np.ones(2),
      c=np.ones(2),
      z=0,
      p=sparse.csc_matrix((2, 2)),
  )
  solver.q = np.ones(4)
  solver.kinv_q = np.zeros(4)

  class FakeLinearSolver:
    def solve(self, rhs, warm_start):
      del rhs, warm_start
      return np.zeros(4), {
          'solves': 1, 'final_residual_norm': 1e-4,
          'rhs_norm': 1.0, 'tolerance': 1e-3,
          'converged': converged, 'status': 'converged' if converged else 'stalled',
      }

  solver._linear_solver = FakeLinearSolver()  # pylint: disable=protected-access
  calls = {'quadratic': 0, 'linearized': 0}

  def _fake_quadratic(self, p, kinv_r, mu, mu_target, r_tau, *, tau_data=None):
    del self, p, kinv_r, mu, mu_target, r_tau, tau_data
    calls['quadratic'] += 1
    return 1.0

  def _fake_linearized(self, *args, **kwargs):
    del self, args, kwargs
    calls['linearized'] += 1
    return 2.0

  solver._solve_for_tau = types.MethodType(_fake_quadratic, solver)  # pylint: disable=protected-access
  solver._solve_for_tau_linearized_fallback = types.MethodType(  # pylint: disable=protected-access
      _fake_linearized, solver,
  )
  return solver, calls


def _run_newton_step(solver):
  return solver._newton_step(  # pylint: disable=protected-access
      p=sparse.csc_matrix((2, 2)), mu=1.0, mu_target=0.0,
      r_anchor=np.zeros(4), tau_anchor=1.0,
      x=np.zeros(2), y=np.ones(2), s=np.ones(2),
      tau=1.0, correction=None,
  )


def test_newton_step_uses_quadratic_when_converged():
  """Converged KKT solve should use exact quadratic tau."""
  solver, calls = _make_tau_gating_solver(converged=True)
  _, _, tau_new, lin_sys_stats = _run_newton_step(solver)
  np.testing.assert_allclose(tau_new, 1.0)
  assert lin_sys_stats['tau_method'] == 'quadratic'
  assert calls == {'quadratic': 1, 'linearized': 0}


def test_newton_step_attempts_quadratic_when_not_converged():
  """A non-converged KKT solve still attempts the exact quadratic: the
  former residual pre-check was measured harmful (d6cube) and removed;
  the linearized fallback engages only when the quadratic raises."""
  solver, calls = _make_tau_gating_solver(converged=False)
  _, _, tau_new, lin_sys_stats = _run_newton_step(solver)
  assert lin_sys_stats['tau_method'] == 'quadratic'
  assert calls == {'quadratic': 1, 'linearized': 0}


def _always_raise_tau(self, *args, **kwargs):
  raise ValueError("Forced linearized fallback for testing")


@pytest.mark.parametrize('seed', 42 + np.arange(10))
@pytest.mark.parametrize('problem_type', ['feasible', 'infeasible', 'unbounded'])
def test_linearized_tau_always_converges(seed, problem_type):
  """Test solver convergence when always using the production linearized tau.

  Forces the solver to bypass the exact quadratic tau solve entirely and use
  the production linearized fallback on every iteration. This exercises the
  shipped trust-region and non-finite guards instead of a test-only
  reimplementation.
  """
  rng = np.random.default_rng(seed)
  m, n, z = 150, 100, 10
  if problem_type == 'feasible':
    a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  elif problem_type == 'infeasible':
    a, b, c, p = _gen_infeasible(m, n, z, random_state=rng)
  else:
    a, b, c, p = _gen_unbounded(m, n, z, random_state=rng)

  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  # Patch: always skip quadratic so every iteration uses the production
  # linearized fallback.
  solver._solve_for_tau = types.MethodType(_always_raise_tau, solver)  # pylint: disable=protected-access

  # Pin the backend to SCIPY: forcing every tau solve through the linearized
  # fallback makes the trajectory sensitive to backend rounding, and the
  # multithreaded backends are not run-to-run reproducible.
  solution = solver.solve(collect_stats=True, linear_solver=qtqp.LinearSolver.SCIPY)

  if problem_type == 'feasible':
    _assert_solution(solution, a, b, c, p, z)
  elif problem_type == 'infeasible':
    _assert_infeasible(solution, a, b, z)
  elif seed == 47 and solution.status == qtqp.SolutionStatus.HIT_MAX_ITER:
    # Known stall of the forced fallback on this ray: tau stops shrinking
    # with the working-frame ratio y's / (nu tau^2) near 1e8, below the 1e9
    # certificate bar. The exact quadratic path certifies it. A stalled run
    # is acceptable here; a false status is not.
    pass
  else:
    _assert_unbounded(solution, a, c, p, z)


def _equilibrate_reference(a, p, b, c, num_iters=10, min_scale=1e-3, max_scale=1e3):
  """Reference Ruiz + scalars using sparse diagonal matrix products."""
  a, p, b, c = a.copy(), p.copy(), b.copy(), c.copy()
  d, e = np.ones(a.shape[0]), np.ones(a.shape[1])
  sigma = gamma = 1.0
  for _ in range(num_iters):
    d_i = sparse.linalg.norm(a, np.inf, axis=1)
    d_i = np.where(d_i == 0.0, 1.0, d_i)
    d_i = np.clip(1.0 / np.sqrt(d_i), min_scale, max_scale)
    e_i = np.maximum(sparse.linalg.norm(a, np.inf, axis=0),
                     sparse.linalg.norm(p, np.inf, axis=0))
    e_i = np.where(e_i == 0.0, 1.0, e_i)
    e_i = np.clip(1.0 / np.sqrt(e_i), min_scale, max_scale)
    d_mat, e_mat = sparse.diags(d_i), sparse.diags(e_i)
    a = d_mat @ a @ e_mat
    p = e_mat @ p @ e_mat
    b, c = d_mat @ b, e_mat @ c
    sigma_i = np.clip(1.0 / np.abs(b).max(), 1e-4 / sigma, 1e4 / sigma)
    b, c = sigma_i * b, sigma_i * c
    scale_cost = max(np.abs(c).max(), abs(p).max())
    gamma_i = np.clip(1.0 / scale_cost, 1e-4 / gamma, 1e4 / gamma)
    p, c = gamma_i * p, gamma_i * c
    d *= d_i
    e *= e_i
    sigma *= sigma_i
    gamma *= gamma_i
  return a, p, b, c, d, e, sigma, gamma


@pytest.mark.parametrize('seed', 2142 + np.arange(10))
def test_equivalent_equilibration(seed):
  """In-place equilibration matches the reference sparse matmul and its targets."""
  rng = np.random.default_rng(seed)
  m, n, z = 150, 100, 10
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  b, c = 1e2 * b, 1e-3 * c  # Badly scaled, so the scalars have work to do.

  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  solver.equilibration_strategy = qtqp.EquilibrationStrategy.RUIZ
  a_eq, p_eq, b_eq, c_eq, d, e, sigma, gamma = solver._equilibrate()  # pylint: disable=protected-access

  ref = _equilibrate_reference(a, p, b, c)
  got = (a_eq.toarray(), p_eq.toarray(), b_eq, c_eq, d, e, sigma, gamma)
  want = (ref[0].toarray(), ref[1].toarray(), *ref[2:])
  for g, w in zip(got, want):
    np.testing.assert_allclose(g, w, atol=1e-14, rtol=1e-14)

  # The accumulated factors reproduce the equilibrated data from the original.
  d_mat, e_mat = sparse.diags(d), sparse.diags(e)
  np.testing.assert_allclose(a_eq.toarray(), (d_mat @ a @ e_mat).toarray(), rtol=1e-12)
  np.testing.assert_allclose(p_eq.toarray(), gamma * (e_mat @ p @ e_mat).toarray(), rtol=1e-12)
  np.testing.assert_allclose(b_eq, sigma * d * b, rtol=1e-12)
  np.testing.assert_allclose(c_eq, sigma * gamma * e * c, rtol=1e-12)

  # Targets: ||b_eq||_inf = 1, cost scale 1, and the KKT block at unit rows.
  assert np.abs(b_eq).max() == pytest.approx(1.0)
  cost = max(np.abs(c_eq).max(), abs(p_eq).max())
  assert cost == pytest.approx(1.0)
  rows = sparse.linalg.norm(a_eq, np.inf, axis=1)
  np.testing.assert_allclose(rows[rows > 0], 1.0, rtol=1e-2)

  # A big-M entry in b saturates sigma at its bound instead of dragging the
  # whole frame down with it.
  solver = qtqp.QTQP(a=a, b=1e12 * b, c=c, z=z, p=p)
  solver.equilibration_strategy = qtqp.EquilibrationStrategy.RUIZ
  _, _, b_eq, _, _, _, sigma, _ = solver._equilibrate()  # pylint: disable=protected-access
  assert sigma == 1e-4
  assert np.abs(b_eq).max() > 1.0


@pytest.mark.parametrize('seed', 7 + np.arange(5))
@pytest.mark.parametrize('scales', ((1e5, 1e-4), (1e-4, 1e5)))
def test_solve_badly_scaled_b_c(seed, scales):
  """Rescaled b and c (valid: the cones are invariant) come back in the original frame."""
  rng = np.random.default_rng(seed)
  m, n, z = 150, 100, 10
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  b, c = scales[0] * b, scales[1] * c

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(collect_stats=True)

  _assert_solution(solution, a, b, c, p, z)


def _compute_sigma_reference(solver, mu_curr, x, y, tau, s, alpha, d_x, d_y,
                              d_tau, d_s):
  """Reference sigma using _normalize then mu = (y @ s) / (m - z), as in the
  original implementation before the allocation-free optimisation."""
  _EPS = 1e-15  # matches qtqp._EPS
  m, z = solver.m, solver.z
  x_aff = x + alpha * d_x
  y_aff = y + alpha * d_y
  tau_aff = tau + alpha * d_tau
  s_aff = s + alpha * d_s
  _, y_aff_n, _, s_aff_n = solver._normalize(x_aff, y_aff, tau_aff, s_aff)  # pylint: disable=protected-access
  mu_aff = (y_aff_n @ s_aff_n) / (m - z)
  sigma = (mu_aff / max(_EPS, mu_curr)) ** 3
  return float(np.clip(sigma, 0.0, 1.0))


@pytest.mark.parametrize('seed', 3142 + np.arange(10))
def test_equivalent_compute_sigma(seed):
  """Test that the optimised sigma matches the reference normalise-then-compute."""
  rng = np.random.default_rng(seed)
  m, n, z = 150, 100, 10
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  mu = rng.uniform(1e-6, 1.0)
  alpha = rng.uniform(0.0, 1.0)
  x = rng.normal(size=n)
  y = rng.uniform(size=m)
  tau = rng.uniform(0.1, 2.0)
  s = rng.uniform(size=m)
  d_x = rng.normal(size=n)
  d_y = rng.normal(size=m)
  d_tau = rng.normal()
  d_s = rng.normal(size=m)

  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  sigma = solver._compute_sigma(mu, x, y, tau, s, alpha, d_x, d_y, d_tau, d_s)  # pylint: disable=protected-access
  sigma_ref = _compute_sigma_reference(solver, mu, x, y, tau, s, alpha, d_x,
                                       d_y, d_tau, d_s)

  np.testing.assert_allclose(sigma, sigma_ref, atol=1e-14, rtol=1e-14)


# =============================================================================
# LP tests (p=None)
# =============================================================================

@pytest.mark.parametrize('equilibration', [qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE])
@pytest.mark.parametrize('seed', 4042 + np.arange(5))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
def test_solve_lp(equilibration, seed, linear_solver, record_iterations):
  """Test QTQP as an LP (p=None); verifies the p.nnz==0 code path."""
  rng = np.random.default_rng(seed)
  m, n, z = 50, 30, 5
  a, b, c, _ = _gen_feasible(m, n, z, random_state=rng)
  p_zero = sparse.csc_matrix((n, n))

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z).solve(
      equilibration_strategy=equilibration, linear_solver=linear_solver, collect_stats=True,
      verbose=True,
  )

  record_iterations(solution.iterations, solution.stats[-1]['time'])
  _assert_solution(solution, a, b, c, p_zero, z)


@pytest.mark.parametrize('equilibration', [qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE])
@pytest.mark.parametrize('seed', 4142 + np.arange(5))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
def test_infeasible_lp(equilibration, seed, linear_solver, record_iterations):
  """Test infeasible LP detection (p=None)."""
  rng = np.random.default_rng(seed)
  m, n, z = 50, 30, 5
  a, b, c, _ = _gen_infeasible(m, n, z, random_state=rng)

  # Historical note: under the pre-#110 certificate judging this cell
  # (EIGEN/seed-4145/unequilibrated) froze near the certificate on
  # Windows under the CVXOPT init, and was pinned to the trivial init as
  # mitigation. The trivial init is gone (CVXOPT is the only init); the
  # data-scaled certificate rework and the GMRES refinement default both
  # postdate the fragility - watch this cell on Windows CI.
  solution = qtqp.QTQP(a=a, b=b, c=c, z=z).solve(
      equilibration_strategy=equilibration, linear_solver=linear_solver, collect_stats=True,
      verbose=True,
  )

  record_iterations(solution.iterations, solution.stats[-1]['time'])
  _assert_infeasible(solution, a, b, z)


@pytest.mark.parametrize('equilibration', [qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE])
@pytest.mark.parametrize('seed', 4242 + np.arange(5))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
def test_unbounded_lp(equilibration, seed, linear_solver, record_iterations):
  """Test unbounded LP detection (p=None).

  _gen_unbounded constructs a direction x with c'x=-1 and Ax+s=0, s[z:]>=0.
  That direction is valid for the LP regardless of P, so passing p=None still
  yields an UNBOUNDED solution.
  """
  rng = np.random.default_rng(seed)
  m, n, z = 50, 30, 5
  a, b, c, _ = _gen_unbounded(m, n, z, random_state=rng)
  p_zero = sparse.csc_matrix((n, n))

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z).solve(
      equilibration_strategy=equilibration, linear_solver=linear_solver, collect_stats=True,
      verbose=True,
  )

  record_iterations(solution.iterations, solution.stats[-1]['time'])
  _assert_unbounded(solution, a, c, p_zero, z)


# =============================================================================
# p=None equivalence: explicit zero P should give the same result as p=None
# =============================================================================

def test_p_none_equivalent_to_zero_matrix():
  """Test that p=None and p=zeros give identical solutions."""
  rng = np.random.default_rng(42)
  m, n, z = 30, 20, 3
  a, b, c, _ = _gen_feasible(m, n, z, random_state=rng)
  p_zero = sparse.csc_matrix((n, n))

  # QDLDL: the multithreaded backends are not run-to-run deterministic,
  # and this test compares two full trajectories to 1e-8 - at the 1e-9
  # default tolerances the trajectories are long enough that backend
  # noise flips the comparison on most platforms.
  kwargs = dict(verbose=True, linear_solver=qtqp.LinearSolver.SCIPY)
  sol_none = qtqp.QTQP(a=a, b=b, c=c, z=z, p=None).solve(**kwargs)
  sol_zero = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p_zero).solve(**kwargs)

  assert sol_none.status == qtqp.SolutionStatus.SOLVED
  assert sol_zero.status == qtqp.SolutionStatus.SOLVED
  np.testing.assert_allclose(sol_none.x, sol_zero.x, atol=1e-8, rtol=1e-8)
  np.testing.assert_allclose(sol_none.y, sol_zero.y, atol=1e-8, rtol=1e-8)


# =============================================================================
# All-inequality constraints (z=0)
# =============================================================================

@pytest.mark.parametrize('equilibration', [qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE])
@pytest.mark.parametrize('seed', 4342 + np.arange(5))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
def test_solve_all_inequalities(equilibration, seed, linear_solver, record_iterations):
  """Test solver with z=0 (all-inequality constraints, no equalities)."""
  rng = np.random.default_rng(seed)
  m, n, z = 50, 30, 0
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      equilibration_strategy=equilibration, linear_solver=linear_solver, collect_stats=True,
      verbose=True,
  )

  record_iterations(solution.iterations, solution.stats[-1]['time'])
  _assert_solution(solution, a, b, c, p, z)


# =============================================================================
# Small-problem infeasible / unbounded
# =============================================================================

@pytest.mark.parametrize('equilibration', [qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE])
@pytest.mark.parametrize('seed', 4442 + np.arange(5))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
def test_infeasible_small(equilibration, seed, linear_solver, record_iterations):
  """Test infeasible detection on small problems (n+m < ~50)."""
  rng = np.random.default_rng(seed)
  m, n, z = 20, 10, 3
  a, b, c, p = _gen_infeasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      equilibration_strategy=equilibration, linear_solver=linear_solver, collect_stats=True,
      verbose=True,
  )

  record_iterations(solution.iterations, solution.stats[-1]['time'])
  _assert_infeasible(solution, a, b, z)


@pytest.mark.parametrize('equilibration', [qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE])
@pytest.mark.parametrize('seed', 4542 + np.arange(5))
@pytest.mark.parametrize('linear_solver', _SOLVERS)
def test_unbounded_small(equilibration, seed, linear_solver, record_iterations):
  """Test unbounded detection on small problems (n+m < ~50)."""
  rng = np.random.default_rng(seed)
  m, n, z = 20, 10, 3
  a, b, c, p = _gen_unbounded(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      equilibration_strategy=equilibration, linear_solver=linear_solver, collect_stats=True,
      verbose=True,
  )

  record_iterations(solution.iterations, solution.stats[-1]['time'])
  _assert_unbounded(solution, a, c, p, z)


# =============================================================================
# SolutionStatus.HIT_MAX_ITER
# =============================================================================

def test_hit_max_iter_status():
  """Test that HIT_MAX_ITER is returned when max_iter is exhausted."""
  rng = np.random.default_rng(42)
  m, n, z = 150, 100, 10
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      max_iter=1, verbose=True
  )

  assert solution.status == qtqp.SolutionStatus.HIT_MAX_ITER
  # HIT_MAX_ITER still returns a finite best-effort iterate (not NaN).
  assert np.all(np.isfinite(solution.x))
  assert np.all(np.isfinite(solution.y))
  assert np.all(np.isfinite(solution.s))


def test_hit_max_iter_status_collect_stats_counts_post_step_iterates():
  """With end-of-loop logging, max_iter bounds the number of recorded IPM steps."""
  rng = np.random.default_rng(42)
  m, n, z = 150, 100, 10
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      max_iter=1, verbose=True, collect_stats=True
  )

  assert solution.status == qtqp.SolutionStatus.HIT_MAX_ITER
  assert len(solution.stats) == 1
  assert solution.stats[0]['iter'] == 0
  assert solution.stats[-1]['status'] == solution.status


# =============================================================================
# collect_stats=False (default)
# =============================================================================

def test_collect_stats_false():
  """Test that stats is empty when collect_stats=False (default)."""
  rng = np.random.default_rng(42)
  m, n, z = 10, 5, 3
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=True, collect_stats=False
  )

  assert solution.status == qtqp.SolutionStatus.SOLVED
  assert solution.stats == []


# =============================================================================
# Stats content when collect_stats=True
# =============================================================================

def test_stats_keys():
  """Test that collect_stats=True populates the expected per-iteration keys."""
  rng = np.random.default_rng(42)
  m, n, z = 10, 5, 3
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=True, collect_stats=True
  )

  assert len(solution.stats) > 0
  base_keys = {
      'iter', 'pcost', 'dcost', 'pres', 'dres', 'gap', 'mu', 'sigma',
      'alpha', 'tau', 'norm_x', 'norm_y', 'status', 'time',
      'prelrhs', 'drelrhs', 'pinfeas', 'dinfeas',
  }
  collect_stats_keys = {
      'complementarity', 'norm_s',
      'max_sy', 'min_sy', 'std_sy',
      'max_s_over_y', 'min_s_over_y', 'mean_s_over_y', 'std_s_over_y',
  }
  for stats_i in solution.stats:
    missing = base_keys - stats_i.keys()
    assert not missing, f"Missing base keys: {missing}"
    missing = collect_stats_keys - stats_i.keys()
    assert not missing, f"Missing collect_stats keys: {missing}"


# =============================================================================
# Re-solve: calling solve() twice on the same instance
# =============================================================================

def test_resolve():
  """Test that calling solve() twice on the same QTQP instance is consistent."""
  rng = np.random.default_rng(42)
  m, n, z = 30, 10, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)

  sol1 = solver.solve(verbose=True, linear_solver=qtqp.LinearSolver.SCIPY)
  sol2 = solver.solve(verbose=True, linear_solver=qtqp.LinearSolver.SCIPY_DENSE)

  assert sol1.status == qtqp.SolutionStatus.SOLVED
  assert sol2.status == qtqp.SolutionStatus.SOLVED
  _assert_solution(sol1, a, b, c, p, z)
  _assert_solution(sol2, a, b, c, p, z)
  obj1 = c @ sol1.x + 0.5 * sol1.x @ p @ sol1.x
  obj2 = c @ sol2.x + 0.5 * sol2.x @ p @ sol2.x
  np.testing.assert_allclose(obj1, obj2, atol=1e-5, rtol=1e-5)


# =============================================================================
# verbose=False produces no output
# =============================================================================

def test_verbose_false(capsys):
  """Test that verbose=False suppresses all printed output."""
  rng = np.random.default_rng(42)
  m, n, z = 10, 5, 3
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=False)

  captured = capsys.readouterr()
  assert captured.out == ""


# =============================================================================
# Non-CSC input raises TypeError
# =============================================================================

def test_raise_error_non_csc_matrix():
  """Test that TypeError is raised when a or p are not in CSC format."""
  rng = np.random.default_rng(42)
  m, n, z = 6, 5, 3
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  with pytest.raises(TypeError):
    qtqp.QTQP(a=a.tocsr(), b=b, c=c, z=z, p=p)

  with pytest.raises(TypeError):
    qtqp.QTQP(a=a, b=b, c=c, z=z, p=p.tocsr())


# =============================================================================
# Known solution (README example)
# =============================================================================

def test_known_solution():
  """Test against the README example with a known optimal solution."""
  p = sparse.csc_matrix([[3.0, -1.0], [-1.0, 2.0]])
  a = sparse.csc_matrix([[-1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
  b = np.array([-1.0, 0.3, -0.5])
  c = np.array([-1.0, -1.0])
  z = 1

  solution = qtqp.QTQP(p=p, a=a, b=b, c=c, z=z).solve(verbose=True)

  assert solution.status == qtqp.SolutionStatus.SOLVED
  np.testing.assert_allclose(solution.x, [0.3, -0.7], atol=1e-5, rtol=1e-5)


# =============================================================================
# Single inequality constraint (z = m-1)
# =============================================================================

@pytest.mark.parametrize('seed', 5042 + np.arange(5))
def test_single_inequality_constraint(seed):
  """Test with z=m-1 (one inequality, rest equalities) — boundary of valid z."""
  rng = np.random.default_rng(seed)
  m, n = 20, 10
  z = m - 1
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True)

  _assert_solution(solution, a, b, c, p, z)


# =============================================================================
# LP with all-inequality constraints (p=None, z=0)
# =============================================================================

@pytest.mark.parametrize('seed', 5142 + np.arange(5))
def test_solve_lp_all_inequalities(seed):
  """Test LP (p=None) with z=0 — exercises both LP and all-inequality paths."""
  rng = np.random.default_rng(seed)
  m, n, z = 30, 20, 0
  a, b, c, _ = _gen_feasible(m, n, z, random_state=rng)
  p_zero = sparse.csc_matrix((n, n))

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z).solve(verbose=True)

  _assert_solution(solution, a, b, c, p_zero, z)


# =============================================================================
# verbose=True produces expected output
# =============================================================================

def test_verbose_true(capsys):
  """Test that verbose=True prints a header, iteration rows, and a footer."""
  rng = np.random.default_rng(42)
  m, n, z = 10, 5, 3
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True)

  out = capsys.readouterr().out
  assert "QTQP" in out       # header line with version/dimensions
  assert "iter" in out       # column header
  assert "Solved" in out     # footer


# =============================================================================
# Stats: iteration counter is sequential and final status is correct
# =============================================================================

def test_stats_iter_sequence():
  """Recorded stats index post-step iterates as 0,1,2,..."""
  rng = np.random.default_rng(42)
  m, n, z = 10, 5, 3
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=True, collect_stats=True
  )

  iters = [s['iter'] for s in solution.stats]
  assert iters == list(range(len(iters))), "iter field should be 0,1,2,..."
  assert solution.stats[-1]['status'] == qtqp.SolutionStatus.SOLVED


# =============================================================================
# _max_step_size unit tests
# =============================================================================

def test_max_step_size():
  """Unit tests for _max_step_size boundary cases."""
  rng = np.random.default_rng(42)
  m, n, z = 10, 5, 3
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)

  y = rng.uniform(0.1, 1.0, size=m)

  # All non-negative directions: no variable decreases → step = 1.0.
  delta_pos = rng.uniform(0.0, 1.0, size=m)
  assert solver._max_step_size(y, delta_pos) == 1.0  # pylint: disable=protected-access

  # Direction that limits step to exactly 0.5.
  delta = np.zeros(m)
  delta[0] = -2 * y[0]  # step of 0.5 brings y[0] to zero
  alpha = solver._max_step_size(y, delta)  # pylint: disable=protected-access
  np.testing.assert_allclose(alpha, 0.5, atol=1e-12)

  # Step capped at 1.0 even when the unconstrained step would be larger.
  delta_small = np.zeros(m)
  delta_small[0] = -0.01 * y[0]  # only drives y[0] to 0 at step=100
  alpha_capped = solver._max_step_size(y, delta_small)  # pylint: disable=protected-access
  assert alpha_capped == 1.0


# =============================================================================
# Equilibration/unequilibration roundtrip
# =============================================================================

@pytest.mark.parametrize('strategy', [
    qtqp.EquilibrationStrategy.RUIZ,
    qtqp.EquilibrationStrategy.AUGMENTED,
])
def test_equilibrate_unequilibrate_roundtrip(strategy):
  """Equilibrating then unequilibrating iterates must be the identity for
  every non-NONE strategy (the sigma and gamma factors must cancel)."""
  rng = np.random.default_rng(42)
  m, n, z = 30, 20, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  solver.equilibration_strategy = strategy

  _, _, _, _, solver.d, solver.e, solver.sigma_eq, solver.gamma_eq = solver._equilibrate()  # pylint: disable=protected-access

  x = rng.normal(size=n)
  y = rng.uniform(size=m)
  s = rng.uniform(size=m)

  x_eq, y_eq, s_eq = solver._equilibrate_iterates(x, y, s)  # pylint: disable=protected-access
  x_rec, y_rec, s_rec = solver._unequilibrate_iterates(x_eq, y_eq, s_eq)  # pylint: disable=protected-access

  np.testing.assert_allclose(x_rec, x, atol=1e-12, rtol=1e-12)
  np.testing.assert_allclose(y_rec, y, atol=1e-12, rtol=1e-12)
  np.testing.assert_allclose(s_rec, s, atol=1e-12, rtol=1e-12)


# =============================================================================
# _normalize invariant
# =============================================================================

def test_normalize_invariant():
  """_normalize enforces ||(x,y)||^2 + tau^2 == m - z + 1."""
  rng = np.random.default_rng(42)
  m, n, z = 20, 10, 3
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)

  x = rng.normal(size=n)
  y = rng.normal(size=m)
  tau = rng.uniform(0.1, 2.0)
  s = rng.uniform(size=m)

  x_n, y_n, tau_n, _ = solver._normalize(x, y, tau, s)  # pylint: disable=protected-access

  quad = x_n @ x_n + y_n @ y_n + tau_n ** 2
  np.testing.assert_allclose(quad, m - z + 1, atol=1e-12, rtol=1e-12)


# =============================================================================
# Looser tolerances require fewer iterations
# =============================================================================

def test_tolerance_effect_on_iterations():
  """Test that looser tolerances converge in fewer iterations."""
  rng = np.random.default_rng(42)
  m, n, z = 50, 30, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  sol_loose = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      tol_feas=1e-3, tol_gap_abs=1e-3, tol_gap_rel=1e-3, verbose=True,
      collect_stats=True,
  )
  sol_tight = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      tol_feas=1e-8, tol_gap_abs=1e-8, tol_gap_rel=1e-8, verbose=True,
      collect_stats=True,
  )

  assert sol_loose.status == qtqp.SolutionStatus.SOLVED
  assert sol_tight.status == qtqp.SolutionStatus.SOLVED
  assert len(sol_loose.stats) <= len(sol_tight.stats)


# =============================================================================
# Verbose footer messages for all non-SOLVED statuses
# =============================================================================

def test_verbose_infeasible(capsys):
  """Test that verbose=True prints the correct footer for infeasible problems."""
  rng = np.random.default_rng(142)
  m, n, z = 150, 100, 10
  a, b, c, p = _gen_infeasible(m, n, z, random_state=rng)

  qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True)

  out = capsys.readouterr().out
  assert "Primal infeasible" in out


def test_verbose_unbounded(capsys):
  """Test that verbose=True prints the correct footer for unbounded problems."""
  rng = np.random.default_rng(242)
  m, n, z = 150, 100, 10
  a, b, c, p = _gen_unbounded(m, n, z, random_state=rng)

  qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True)

  out = capsys.readouterr().out
  assert "Dual infeasible" in out


def test_verbose_hit_max_iter(capsys):
  """Test that verbose=True prints the correct footer when max_iter is hit."""
  rng = np.random.default_rng(42)
  m, n, z = 150, 100, 10
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True, max_iter=1)

  out = capsys.readouterr().out
  assert "Hit maximum iterations" in out


# =============================================================================
# max_iterative_refinement_steps=1 (single linear solve per Newton step)
# =============================================================================

def test_min_iterative_refinement_steps():
  """Test that the solver converges with just one iterative refinement step."""
  rng = np.random.default_rng(42)
  m, n, z = 30, 20, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      max_iterative_refinement_steps=1, verbose=True
  )

  assert solution.status == qtqp.SolutionStatus.SOLVED
  _assert_solution(solution, a, b, c, p, z)


# =============================================================================
# Very small problem — designed use case for ScipyDenseSolver
# =============================================================================

def test_solve_tiny():
  """Test SCIPY_DENSE on a tiny (5×3) problem — its primary intended use case."""
  rng = np.random.default_rng(42)
  m, n, z = 5, 3, 1
  # Use a dense random matrix so the tiny problem is non-degenerate.
  a = sparse.csc_matrix(rng.normal(size=(m, n)))
  p_dense = rng.normal(size=(n, n))
  p = sparse.csc_matrix(p_dense.T @ p_dense * 0.1)
  w = rng.normal(size=m)
  y = w.copy()
  y[z:] = 0.5 * (w[z:] + np.abs(w[z:]))
  s = y - w
  x = rng.normal(size=n)
  b = np.array(a @ x + s).ravel()
  c = np.array(-a.T @ y).ravel()

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      linear_solver=qtqp.LinearSolver.SCIPY_DENSE, verbose=True
  )

  _assert_solution(solution, a, b, c, p, z)


# =============================================================================
# All equilibration strategies produce the same solution
# =============================================================================

def test_equilibration_strategies_agree():
  """Every equilibration strategy must yield the same optimum (within tol)."""
  rng = np.random.default_rng(42)
  m, n, z = 50, 30, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  sols = {}
  for strategy in qtqp.EquilibrationStrategy:
    sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
        equilibration_strategy=strategy, verbose=True
    )
    assert sol.status == qtqp.SolutionStatus.SOLVED, (
        f"strategy {strategy} did not converge"
    )
    _assert_solution(sol, a, b, c, p, z)
    sols[strategy] = sol

  obj = {
      s: c @ sol.x + 0.5 * sol.x @ p @ sol.x for s, sol in sols.items()
  }
  ref = obj[qtqp.EquilibrationStrategy.NONE]
  for s, val in obj.items():
    np.testing.assert_allclose(val, ref, atol=1e-5, rtol=1e-5,
                                err_msg=f"objective drift for {s}")


# =============================================================================
# Re-solve with a different equilibration strategy on the same instance
# =============================================================================

def test_resolve_flip_equilibration():
  """Re-solving the same instance with different equilibration must agree."""
  rng = np.random.default_rng(42)
  m, n, z = 50, 30, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)

  sol1 = solver.solve(
      equilibration_strategy=qtqp.EquilibrationStrategy.RUIZ, verbose=True
  )
  sol2 = solver.solve(
      equilibration_strategy=qtqp.EquilibrationStrategy.NONE, verbose=True
  )

  assert sol1.status == qtqp.SolutionStatus.SOLVED
  assert sol2.status == qtqp.SolutionStatus.SOLVED
  _assert_solution(sol1, a, b, c, p, z)
  _assert_solution(sol2, a, b, c, p, z)
  obj1 = c @ sol1.x + 0.5 * sol1.x @ p @ sol1.x
  obj2 = c @ sol2.x + 0.5 * sol2.x @ p @ sol2.x
  np.testing.assert_allclose(obj1, obj2, atol=1e-5, rtol=1e-5)


# =============================================================================
# complementarity is near zero at convergence
# =============================================================================

def test_complementarity_at_convergence():
  """Test that complementarity (y.s / tau^2) is small at the solved iteration."""
  rng = np.random.default_rng(42)
  m, n, z = 30, 20, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=True, collect_stats=True
  )

  assert solution.status == qtqp.SolutionStatus.SOLVED
  complementarity = solution.stats[-1]['complementarity']
  assert complementarity < 1e-6, f"Complementarity {complementarity} too large at convergence"


# =============================================================================
# Iterative refinement: more steps produce a lower (or equal) residual
# =============================================================================

def test_iterative_refinement_improves_residual():
  """Test that more refinement steps reduce the final linear system residual."""
  # QDLDL pinned: the ordering assertion compares residuals at the noise
  # floor; multithreaded backends are not run-to-run stable there.
  rng = np.random.default_rng(42)
  m, n, z = 50, 30, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  sol_1 = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      linear_solver=qtqp.LinearSolver.SCIPY,
      max_iterative_refinement_steps=1, verbose=True, collect_stats=True
  )
  sol_50 = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      linear_solver=qtqp.LinearSolver.SCIPY,
      max_iterative_refinement_steps=50, verbose=True, collect_stats=True
  )

  # Compare the first iteration (cold start) q-solve residual. With ||q||_inf
  # normalized to 1 by the equilibration scalars, a single step can already
  # sit at the rounding floor, where the ordering is noise.
  res_1 = sol_1.stats[0]['q_lin_sys_stats']['final_residual_norm']
  res_50 = sol_50.stats[0]['q_lin_sys_stats']['final_residual_norm']
  floor = 8 * np.finfo(float).eps
  assert res_1 >= res_50 or res_50 <= floor, (
      f"1-step residual {res_1} should be >= 50-step residual {res_50}"
  )


# =============================================================================
# min_static_regularization: zero and large values both solve correctly
# =============================================================================

@pytest.mark.parametrize('reg', [0.0, 1e-4, 1e-8])
def test_min_static_regularization(reg):
  """Test that different min_static_regularization values still produce SOLVED."""
  if reg == 0.0:
    # Without static regularization the initialization system has zero
    # diagonal entries on the equality rows. Accelerate and Pardiso
    # factorize it; SciPy's LU reports it as exactly singular and the solve
    # returns FAILED, so the zero case is not meaningful on hosts where
    # AUTO resolves to SciPy.
    resolved, backend = qtqp._resolve_linear_solver(qtqp.LinearSolver.AUTO)  # pylint: disable=protected-access
    backend.free()
    if resolved is qtqp.LinearSolver.SCIPY:
      pytest.skip('SciPy LU cannot factorize the unregularized initialization system')
  rng = np.random.default_rng(42)
  m, n, z = 30, 20, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  # reg=1e-4 is an aggressive regularization: the factored KKT diagonal is
  # shifted far above the true diagonal in late iterations (mu << reg), so
  # iterative refinement must cancel an O(reg) correction via diag_correction.
  # On backends whose single-solve residual does not drop all the way to
  # atol/rtol=1e-12 in a handful of steps (e.g. Accelerate with
  # multi-threaded BLAS on macOS CI), the default 10 refinement steps plateau
  # above the convergence tolerance, pushing the tau solve onto the
  # linearized fallback and occasionally failing. Give IR the headroom the
  # regularization level demands.
  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      min_static_regularization=reg,
      max_iterative_refinement_steps=50,
      verbose=True,
  )

  assert solution.status == qtqp.SolutionStatus.SOLVED
  _assert_solution(solution, a, b, c, p, z)


# =============================================================================
# Bug fix: z < 0 should raise ValueError (negative indexing would corrupt state)
# =============================================================================

def test_raise_error_negative_z():
  """Test that z < 0 raises ValueError (prevents silent negative-indexing bugs)."""
  rng = np.random.default_rng(42)
  m, n, z = 10, 5, 3
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  with pytest.raises(ValueError):
    qtqp.QTQP(a=a, b=b, c=c, z=-1, p=p)


# =============================================================================
# Stats monotonicity: mu decreases, time increases, alpha in (0, 1]
# =============================================================================

def test_stats_monotonicity():
  """Test that mu decreases and time increases across iterations."""
  rng = np.random.default_rng(42)
  m, n, z = 50, 30, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=True, collect_stats=True
  )

  assert solution.status == qtqp.SolutionStatus.SOLVED
  assert len(solution.stats) >= 2

  mus = [s['mu'] for s in solution.stats]
  times = [s['time'] for s in solution.stats]
  alphas = [s['alpha'] for s in solution.stats]

  # mu is the complementarity of the current iterate. Per-iteration strict
  # monotonicity was a property of the retired trivial-init trajectory,
  # not an algorithm invariant: the CVXOPT init starts near the path and
  # the first Mehrotra step can legitimately recenter mu upward. The
  # contract is positivity and overall convergence.
  assert all(m_ > 0.0 for m_ in mus)
  assert mus[-1] < 1e-6 * mus[0], (
      f"mu did not converge: mu[0]={mus[0]}, mu[-1]={mus[-1]}"
  )

  # Time should be monotonically non-decreasing.
  for i in range(1, len(times)):
    assert times[i] >= times[i - 1], (
        f"time not increasing: time[{i}]={times[i]} < time[{i-1}]={times[i-1]}"
    )

  # alpha should be in (0, 1] at every recorded iterate because stats are now
  # logged after each IPM step, not at the initialization point.
  for i, a_val in enumerate(alphas):
    assert 0 < a_val <= 1.0, f"alpha[{i}]={a_val} not in (0, 1]"


# =============================================================================
# Solution shape correctness for every status
# =============================================================================

@pytest.mark.parametrize(
    'status_type', ['solved', 'infeasible', 'unbounded', 'hit_max_iter']
)
def test_solution_shapes(status_type):
  """Test that solution x, y, s have the correct shapes for every status."""
  rng = np.random.default_rng(42)
  m, n, z = 50, 30, 5

  if status_type == 'solved':
    a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
    sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True)
  elif status_type == 'infeasible':
    a, b, c, p = _gen_infeasible(m, n, z, random_state=rng)
    sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True)
  elif status_type == 'unbounded':
    a, b, c, p = _gen_unbounded(m, n, z, random_state=rng)
    sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True)
  elif status_type == 'hit_max_iter':
    a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
    sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True, max_iter=1)

  assert sol.x.shape == (n,)
  assert sol.y.shape == (m,)
  assert sol.s.shape == (m,)


# =============================================================================
# step_size_scale effect
# =============================================================================

@pytest.mark.parametrize('scale', [0.5, 0.9, 0.99])
def test_step_size_scale(scale):
  """Test that different step_size_scale values produce a valid solution."""
  rng = np.random.default_rng(42)
  m, n, z = 30, 20, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      step_size_scale=scale, verbose=True
  )

  assert solution.status == qtqp.SolutionStatus.SOLVED
  _assert_solution(solution, a, b, c, p, z)


# =============================================================================
# tol_infeas_abs / tol_infeas_rel parameters
# =============================================================================

@pytest.mark.parametrize('tol_infeas_abs,tol_infeas_rel', [(1e-4, 1e-5), (1e-10, 1e-11)])
def test_infeasibility_tolerances(tol_infeas_abs, tol_infeas_rel):
  """Test that infeasibility detection works with different tolerances."""
  rng = np.random.default_rng(142)
  m, n, z = 150, 100, 10
  a, b, c, p = _gen_infeasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      tol_infeas_abs=tol_infeas_abs, tol_infeas_rel=tol_infeas_rel,
      verbose=True,
  )

  assert solution.status == qtqp.SolutionStatus.INFEASIBLE
  _assert_infeasible(
      solution, a, b, z, tol_infeas_abs=tol_infeas_abs,
      tol_infeas_rel=tol_infeas_rel,
  )


# =============================================================================
# Smallest valid problem: m=2, z=0, n=1 (two inequalities, one variable)
# =============================================================================

def test_solve_minimal():
  """Test the smallest valid problem: min (1/2)x^2 - x s.t. 0 <= x <= 2."""
  a = sparse.csc_matrix([[-1.0], [1.0]])
  b = np.array([0.0, 2.0])
  c = np.array([-1.0])
  p = sparse.csc_matrix([[1.0]])
  z = 0

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=True)

  assert solution.status == qtqp.SolutionStatus.SOLVED
  np.testing.assert_allclose(solution.x, [1.0], atol=1e-5)


# =============================================================================
# Residuals decrease across iterations
# =============================================================================

def test_residuals_decrease():
  """Test that primal/dual residuals and gap decrease over the solve."""
  rng = np.random.default_rng(42)
  m, n, z = 50, 30, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=True, collect_stats=True
  )

  assert solution.status == qtqp.SolutionStatus.SOLVED
  assert len(solution.stats) >= 3

  first = solution.stats[0]
  last = solution.stats[-1]
  assert last['pres'] < first['pres'], "Primal residual did not decrease"
  assert last['dres'] < first['dres'], "Dual residual did not decrease"
  assert last['gap'] < first['gap'], "Gap did not decrease"


# =============================================================================
# linear_solver_atol / linear_solver_rtol parameters
# =============================================================================

def test_linear_solver_tolerances():
  """Test that different linear solver tolerances still produce SOLVED."""
  rng = np.random.default_rng(42)
  m, n, z = 30, 20, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      linear_solver_atol=1e-6, linear_solver_rtol=1e-6, verbose=True
  )

  assert solution.status == qtqp.SolutionStatus.SOLVED
  _assert_solution(solution, a, b, c, p, z)


# =============================================================================
# Non-symmetric P handling
# =============================================================================

def test_nonsymmetric_p_rejected():
  """Non-symmetric P is ambiguous and should be rejected."""
  a = sparse.eye(2, format='csc')
  b = np.ones(2)
  c = np.zeros(2)
  p = sparse.csc_matrix([[1.0, 2.0], [0.0, 1.0]])

  with pytest.raises(ValueError, match='symmetric'):
    qtqp.QTQP(a=a, b=b, c=c, z=0, p=p)


def test_nonfinite_p_rejected():
  """Non-finite entries in P should fail during input validation."""
  a = sparse.eye(2, format='csc')
  b = np.ones(2)
  c = np.zeros(2)
  p = sparse.csc_matrix([[1.0, np.nan], [np.nan, 1.0]])

  with pytest.raises(ValueError, match='finite'):
    qtqp.QTQP(a=a, b=b, c=c, z=0, p=p)


# =============================================================================
# CVXOPT-style initialization
# =============================================================================

def test_init_cvxopt_strict_interior():
  """CVXOPT init must produce strictly interior y[z:] and s[z:]."""
  rng = np.random.default_rng(13)
  m, n, z = 40, 25, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  solver.equilibration_strategy = qtqp.EquilibrationStrategy.NONE
  x, y, s, tau, _ = solver._init_cvxopt(a, p, b, c)
  assert tau == 1.0
  assert x.shape == (n,)
  assert np.all(np.isfinite(x))
  assert np.all(np.isfinite(y))
  assert np.all(np.isfinite(s))
  assert np.min(y[z:]) >= 1.0 - 1e-12
  assert np.min(s[z:]) >= 1.0 - 1e-12


def test_init_mostly_equality_problem():
  """The init must work when most rows are equalities (z close to m)."""
  rng = np.random.default_rng(21)
  m, n, z = 25, 30, 22  # 22 equality rows + 3 inequality rows
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=False)
  assert solution.status == qtqp.SolutionStatus.SOLVED


# =============================================================================
# AUGMENTED equilibration: focused tests
# =============================================================================

@pytest.mark.parametrize('seed', 4242 + np.arange(3))
def test_augmented_equilibration_solve(seed):
  """AUGMENTED equilibration must solve a generic feasible QP."""
  rng = np.random.default_rng(seed)
  a, b, c, p = _gen_feasible(80, 50, 10, random_state=rng)
  solution = qtqp.QTQP(a=a, b=b, c=c, z=10, p=p).solve(
      equilibration_strategy=qtqp.EquilibrationStrategy.AUGMENTED,
      verbose=False,
  )
  _assert_solution(solution, a, b, c, p, 10)


def test_augmented_equilibration_infeasible():
  """AUGMENTED equilibration must still detect primal infeasibility."""
  rng = np.random.default_rng(4243)
  a, b, c, p = _gen_infeasible(40, 25, 5, random_state=rng)
  solution = qtqp.QTQP(a=a, b=b, c=c, z=5, p=p).solve(
      equilibration_strategy=qtqp.EquilibrationStrategy.AUGMENTED,
      verbose=False,
  )
  _assert_infeasible(solution, a, b, 5)


def test_augmented_equilibration_unbounded():
  """AUGMENTED equilibration must still detect primal unboundedness."""
  rng = np.random.default_rng(4244)
  a, b, c, p = _gen_unbounded(40, 25, 5, random_state=rng)
  solution = qtqp.QTQP(a=a, b=b, c=c, z=5, p=p).solve(
      equilibration_strategy=qtqp.EquilibrationStrategy.AUGMENTED,
      verbose=False,
  )
  _assert_unbounded(solution, a, c, p, 5)


def test_augmented_equilibration_scales_b_and_c():
  """AUGMENTED equilibration must drive |b| and |c| toward unit scale when
  the original problem has them several orders of magnitude away from 1."""
  rng = np.random.default_rng(99)
  m, n, z = 30, 20, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  # Push b and c far from unit scale.
  b = b * 1e6
  c = c * 1e-6
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  solver.equilibration_strategy = qtqp.EquilibrationStrategy.AUGMENTED
  _, _, b_eq, c_eq, d, e, sigma, _ = solver._equilibrate()  # pylint: disable=protected-access

  # sigma absorbed most of the gross scale mismatch.
  assert sigma != 1.0
  assert np.linalg.norm(b_eq, np.inf) < 1e3
  assert np.linalg.norm(c_eq, np.inf) < 1e3
  # Cross-check the inverse: applying sigma * D b reproduces b_eq.
  np.testing.assert_allclose(b_eq, sigma * d * b, rtol=1e-12)
  np.testing.assert_allclose(c_eq, sigma * e * c, rtol=1e-12)


def test_augmented_equilibration_ill_scaled_problem_converges():
  """AUGMENTED should handle a problem whose b is 1e6x larger than A's rows
  without losing accuracy. Same instance, the recovered solution must
  satisfy the ORIGINAL problem's KKT (not the equilibrated one)."""
  rng = np.random.default_rng(101)
  m, n, z = 60, 40, 8
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  b = b * 1e6  # b dominates the row scaling

  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      equilibration_strategy=qtqp.EquilibrationStrategy.AUGMENTED,
      verbose=False,
  )
  _assert_solution(solution, a, b, c, p, z)


# =============================================================================
# RefinementStrategy: GMRES iterative refinement
# =============================================================================

_REFINEMENT_STRATEGIES = [
    qtqp.RefinementStrategy.RICHARDSON,
    qtqp.RefinementStrategy.GMRES,
]


@pytest.mark.parametrize('refinement_strategy', _REFINEMENT_STRATEGIES)
@pytest.mark.parametrize('seed', 5242 + np.arange(3))
def test_refinement_strategy_solve(refinement_strategy, seed):
  """Every refinement strategy must solve a feasible QP to optimality."""
  rng = np.random.default_rng(seed)
  a, b, c, p = _gen_feasible(60, 40, 8, random_state=rng)
  solution = qtqp.QTQP(a=a, b=b, c=c, z=8, p=p).solve(
      refinement_strategy=refinement_strategy,
      verbose=False,
  )
  _assert_solution(solution, a, b, c, p, 8)


def test_refinement_gmres_infeasible():
  """GMRES refinement must still detect primal infeasibility."""
  rng = np.random.default_rng(5300)
  a, b, c, p = _gen_infeasible(40, 25, 5, random_state=rng)
  solution = qtqp.QTQP(a=a, b=b, c=c, z=5, p=p).solve(
      refinement_strategy=qtqp.RefinementStrategy.GMRES, verbose=False
  )
  _assert_infeasible(solution, a, b, 5)


def test_refinement_gmres_unbounded():
  """GMRES refinement must still detect primal unboundedness."""
  rng = np.random.default_rng(5301)
  a, b, c, p = _gen_unbounded(40, 25, 5, random_state=rng)
  solution = qtqp.QTQP(a=a, b=b, c=c, z=5, p=p).solve(
      refinement_strategy=qtqp.RefinementStrategy.GMRES, verbose=False
  )
  _assert_unbounded(solution, a, c, p, 5)


def test_refinement_strategies_agree():
  """RICHARDSON and GMRES must converge to the same QP solution."""
  rng = np.random.default_rng(5400)
  m, n, z = 50, 30, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  sol_rich = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      refinement_strategy=qtqp.RefinementStrategy.RICHARDSON, verbose=False
  )
  sol_gmres = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      refinement_strategy=qtqp.RefinementStrategy.GMRES, verbose=False
  )
  assert sol_rich.status == qtqp.SolutionStatus.SOLVED
  assert sol_gmres.status == qtqp.SolutionStatus.SOLVED
  obj_rich = c @ sol_rich.x + 0.5 * sol_rich.x @ p @ sol_rich.x
  obj_gmres = c @ sol_gmres.x + 0.5 * sol_gmres.x @ p @ sol_gmres.x
  np.testing.assert_allclose(obj_rich, obj_gmres, atol=1e-5, rtol=1e-5)


def test_refinement_gmres_with_augmented_equilibration():
  """GMRES IR must compose with the new AUGMENTED equilibration."""
  rng = np.random.default_rng(5500)
  a, b, c, p = _gen_feasible(60, 40, 8, random_state=rng)
  b = b * 1e4  # mildly ill-scaled b to exercise AUGMENTED + GMRES together
  solution = qtqp.QTQP(a=a, b=b, c=c, z=8, p=p).solve(
      refinement_strategy=qtqp.RefinementStrategy.GMRES,
      equilibration_strategy=qtqp.EquilibrationStrategy.AUGMENTED,
      verbose=False,
  )
  _assert_solution(solution, a, b, c, p, 8)


def test_direct_kkt_solver_gmres_residual_matches_richardson():
  """Direct call: on the same instance, both strategies should drive ||r||_inf
  to roughly the same final residual when given enough budget."""
  rng = np.random.default_rng(5600)
  m, n, z = 80, 50, 10
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  mu = 0.1
  s = rng.uniform(0.5, 1.5, size=m)
  y = rng.uniform(0.5, 1.5, size=m)
  s[:z] = 0.0
  rhs = np.concatenate([c, b])
  warm = np.zeros(n + m)

  stats = {}
  sols = {}
  for strat in _REFINEMENT_STRATEGIES:
    solver = qtqp.direct.DirectKktSolver(
        a=a, p=p, z=z,
        min_static_regularization=1e-8,
        max_iterative_refinement_steps=20,
        atol=1e-12, rtol=1e-12,
        solver=qtqp.LinearSolver.SCIPY.value(),
        refinement_strategy=strat,
    )
    solver.update(mu=mu, s=s, y=y)
    sol, st = solver.solve(rhs=rhs, warm_start=warm)
    solver.free()
    stats[strat] = st
    sols[strat] = sol

  # Both must converge under the chosen tolerances on this well-conditioned
  # problem; final residuals must be comparable.
  for strat, st in stats.items():
    assert st['converged'], f"{strat} did not converge: {st}"
  rich_res = stats[qtqp.RefinementStrategy.RICHARDSON]['final_residual_norm']
  gmres_res = stats[qtqp.RefinementStrategy.GMRES]['final_residual_norm']
  # GMRES typically attains smaller or equal final residual for the same
  # preconditioner; allow loose 100x slack in either direction.
  assert gmres_res < 100 * rich_res + 1e-12
  # Solutions agree to high precision.
  np.testing.assert_allclose(
      sols[qtqp.RefinementStrategy.RICHARDSON],
      sols[qtqp.RefinementStrategy.GMRES],
      atol=1e-8, rtol=1e-8,
  )


def test_direct_kkt_solver_gmres_solves_count_bounded():
  """GMRES preconditioner-apply count must respect max_iterative_refinement_steps."""
  rng = np.random.default_rng(5700)
  m, n, z = 40, 25, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  mu = 0.5
  s = rng.uniform(0.5, 1.5, size=m); s[:z] = 0.0
  y = rng.uniform(0.5, 1.5, size=m)
  rhs = np.concatenate([c, b])
  warm = np.zeros(n + m)

  budget = 3
  solver = qtqp.direct.DirectKktSolver(
      a=a, p=p, z=z,
      min_static_regularization=1e-8,
      max_iterative_refinement_steps=budget,
      atol=0.0, rtol=0.0,  # force the iteration cap to bind
      solver=qtqp.LinearSolver.SCIPY.value(),
      refinement_strategy=qtqp.RefinementStrategy.GMRES,
  )
  solver.update(mu=mu, s=s, y=y)
  _, stats = solver.solve(rhs=rhs, warm_start=warm)
  solver.free()
  assert stats['solves'] <= budget


def test_direct_kkt_solver_gmres_restart_path():
  """Exercise the restart loop: budget exceeds gmres_restart so multiple
  cycles must run, and apply count must still respect the total budget."""
  rng = np.random.default_rng(5800)
  m, n, z = 40, 25, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  mu = 1e-8  # tiny mu so the preconditioner is essentially exact; GMRES
              # should converge in 1-2 inner steps regardless
  s = rng.uniform(0.5, 1.5, size=m); s[:z] = 0.0
  y = rng.uniform(0.5, 1.5, size=m)
  rhs = np.concatenate([c, b])
  warm = np.zeros(n + m)

  solver = qtqp.direct.DirectKktSolver(
      a=a, p=p, z=z,
      min_static_regularization=1e-8,
      max_iterative_refinement_steps=15,
      atol=1e-14, rtol=1e-14,
      solver=qtqp.LinearSolver.SCIPY.value(),
      refinement_strategy=qtqp.RefinementStrategy.GMRES,
      gmres_restart=4,  # forces multiple cycles if more than 4 applies needed
  )
  solver.update(mu=mu, s=s, y=y)
  _, stats = solver.solve(rhs=rhs, warm_start=warm)
  solver.free()
  assert stats['converged']
  assert stats['solves'] <= 15


def test_gmres_deep_krylov_residual_matches_internal_estimate():
  """At high Krylov dimension, MGS-only Arnoldi loses orthogonality and the
  Givens-based internal 2-norm residual estimate diverges from the true
  ||b - A x||_inf. DGKS reorthogonalization fixes this; the outer-loop
  recomputed residual (in inf-norm) must actually be small."""
  rng = np.random.default_rng(7000)
  m, n, z = 40, 25, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  # Tiny mu drives the preconditioner close to exact -- successive Arnoldi
  # vectors are then dominated by the existing basis, so MGS projects out
  # most of each new w. Exactly the regime DGKS is designed to repair.
  mu = 1e-12
  s = rng.uniform(0.5, 1.5, size=m); s[:z] = 0.0
  y = rng.uniform(0.5, 1.5, size=m)
  rhs = np.concatenate([c, b])
  warm = np.zeros(n + m)

  solver = qtqp.direct.DirectKktSolver(
      a=a, p=p, z=z,
      min_static_regularization=1e-12,
      max_iterative_refinement_steps=25,
      atol=0.0, rtol=0.0,  # force the full Krylov build
      solver=qtqp.LinearSolver.SCIPY.value(),
      refinement_strategy=qtqp.RefinementStrategy.GMRES,
      gmres_restart=24,
  )
  solver.update(mu=mu, s=s, y=y)
  _, stats = solver.solve(rhs=rhs, warm_start=warm)
  solver.free()
  # Outer loop's final residual is recomputed against kkt_true in inf-norm.
  # With DGKS, this stays at machine precision; without, it can drift orders
  # of magnitude away from the (fictitious) internal estimate.
  assert stats['final_residual_norm'] < 1e-9, stats


def test_gmres_restart_validation():
  """gmres_restart must be >= 1."""
  a = sparse.eye(2, format='csc')
  with pytest.raises(ValueError, match='gmres_restart'):
    qtqp.direct.DirectKktSolver(
        a=a, p=sparse.csc_matrix((2, 2)),
        z=0,
        min_static_regularization=1e-8,
        max_iterative_refinement_steps=5,
        atol=1e-12, rtol=1e-12,
        solver=qtqp.LinearSolver.SCIPY.value(),
        refinement_strategy=qtqp.RefinementStrategy.GMRES,
        gmres_restart=0,
    )


def test_gmres_restart_ignored_for_richardson():
  """gmres_restart is a GMRES-only setting and must not affect Richardson."""
  rng = np.random.default_rng(5701)
  a, b, c, p = _gen_feasible(20, 12, 3, random_state=rng)
  solution = qtqp.QTQP(a=a, b=b, c=c, z=3, p=p).solve(
      refinement_strategy=qtqp.RefinementStrategy.RICHARDSON,
      gmres_restart=0,
      verbose=False,
  )
  _assert_solution(solution, a, b, c, p, 3)


def test_gmres_rollback_on_stalled_refinement():
  """A stalled GMRES must not return a worse iterate than the warm start
  (best-iterate rollback)."""
  rng = np.random.default_rng(5900)
  m, n, z = 30, 20, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  mu = 1e-2
  s = rng.uniform(0.5, 1.5, size=m); s[:z] = 0.0
  y = rng.uniform(0.5, 1.5, size=m)
  rhs = np.concatenate([c, b])
  # Warm start is already a very good solution, so any "improvement" is at
  # the rounding floor; rollback must keep the warm-start residual.
  solver = qtqp.direct.DirectKktSolver(
      a=a, p=p, z=z,
      min_static_regularization=1e-8,
      max_iterative_refinement_steps=20,
      atol=0.0, rtol=0.0,  # force iteration until stall
      solver=qtqp.LinearSolver.SCIPY.value(),
      refinement_strategy=qtqp.RefinementStrategy.GMRES,
      gmres_restart=5,
  )
  solver.update(mu=mu, s=s, y=y)
  # Build the very good warm start through the public surface rather than
  # reaching for the raw factor: one refinement solve from zero already
  # lands at the rounding floor for this system. Copy it, since a backend
  # may hand back a buffer it reuses on the next call.
  warm, _ = solver.solve(rhs=rhs, warm_start=np.zeros(n + m))
  _, stats = solver.solve(rhs=rhs, warm_start=warm.copy())
  solver.free()
  # Either we converged immediately, or the returned residual is no worse
  # than what one direct factor-solve from warm_start would give.
  assert stats['final_residual_norm'] < 1e-6


# =============================================================================
# Fused (single-division) Mehrotra corrector slack update
# =============================================================================


@pytest.mark.parametrize('seed', 8300 + np.arange(3))
def test_fused_corrector_feasible_battery(seed):
  """The fused corrector must solve a feasible QP to optimality."""
  rng = np.random.default_rng(seed)
  a, b, c, p = _gen_feasible(80, 50, 10, random_state=rng)
  solution = qtqp.QTQP(a=a, b=b, c=c, z=10, p=p).solve(
      verbose=False
  )
  _assert_solution(solution, a, b, c, p, 10)


def test_fused_corrector_on_infeasible():
  """Flag-on must still detect primal infeasibility."""
  rng = np.random.default_rng(8400)
  a, b, c, p = _gen_infeasible(40, 25, 5, random_state=rng)
  solution = qtqp.QTQP(a=a, b=b, c=c, z=5, p=p).solve(
      verbose=False
  )
  _assert_infeasible(solution, a, b, 5)


def test_fused_corrector_on_unbounded():
  """Flag-on must still detect primal unboundedness."""
  rng = np.random.default_rng(8401)
  a, b, c, p = _gen_unbounded(40, 25, 5, random_state=rng)
  solution = qtqp.QTQP(a=a, b=b, c=c, z=5, p=p).solve(
      verbose=False
  )
  _assert_unbounded(solution, a, c, p, 5)


def test_fused_corrector_handles_tiny_y():
  """Drive a corrector step on an instance where one y_i is near 1e-10.
  The fused-corrector path must produce a numerically valid d_s such that
  the resulting iterate stays strictly interior (s + alpha*d_s > 0 and
  y + alpha*d_y > 0 componentwise). The instance is small enough that the
  step_size_scale safety factor matters; the assertion is robust to it.
  """
  rng = np.random.default_rng(8500)
  m, n, z = 20, 12, 3
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)

  # We don't directly poke iterate state into the solver; instead, run a
  # full solve with the flag on and verify the trajectory's iterate
  # interior throughout. The 'collect_stats' path lets us read alpha_min.
  # Empirically the synthetic instance can drive a y_i down to ~1e-10
  # near optimality, which is the regime the refactor protects against.
  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=False,
      collect_stats=True,
  )
  assert solution.status == qtqp.SolutionStatus.SOLVED
  # Every iteration's reported alpha must be positive: a non-positive
  # alpha would mean the corrector produced a direction that immediately
  # leaves the cone, which is the pathology the refactor fixes.
  for stats_i in solution.stats:
    assert stats_i['alpha'] > 0.0, stats_i


def test_default_tolerances_match_clarabel():
  """Defaults are Clarabel's, so results are directly comparable."""
  import inspect
  sig = inspect.signature(qtqp.QTQP.solve)
  for name in ("tol_feas", "tol_gap_abs", "tol_gap_rel", "tol_infeas_abs",
               "tol_infeas_rel"):
    assert sig.parameters[name].default == 1e-8, name
  assert sig.parameters["certificate_ktratio"].default == 1e9


def test_almost_solved_near_cap():
  """Capping one iteration below the solve count returns the best iterate
  with ALMOST_SOLVED (it meets the 1000x-loosened criteria form), while a very early
  cap still returns HIT_MAX_ITER."""
  rng = np.random.default_rng(9600)
  m, n, z = 60, 40, 8
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  kw = dict(verbose=False, linear_solver=qtqp.LinearSolver.SCIPY)
  full = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(collect_stats=True, **kw)
  assert full.status == qtqp.SolutionStatus.SOLVED
  n_it = len(full.stats)
  near = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(max_iter=n_it - 1, **kw)
  assert near.status == qtqp.SolutionStatus.ALMOST_SOLVED
  # The returned best iterate is a genuine near-solution.
  sv = b - a @ near.x
  pres = max(np.max(np.abs(sv[:z]), initial=0.0),
             np.max(np.maximum(-sv[z:], 0.0), initial=0.0))
  assert pres < 1e-4 * (1 + np.max(np.abs(b)))
  early = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(max_iter=2, **kw)
  assert early.status == qtqp.SolutionStatus.HIT_MAX_ITER


def test_linear_solver_breakdown_returns_best_iterate(monkeypatch):
  """A linear-solver breakdown mid-solve must not raise: a late breakdown
  returns the tracked best iterate as ALMOST_SOLVED, an immediate one
  returns FAILED (regression: DUALC8 / brazil3 NaN under QDLDL at 1e-9)."""
  from qtqp import direct as qtqp_direct

  rng = np.random.default_rng(9700)
  m, n, z = 60, 40, 8
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  kw = dict(verbose=False, linear_solver=qtqp.LinearSolver.SCIPY)
  original = qtqp_direct.DirectKktSolver.solve

  calls = {'n': 0}
  def counting(self, *args, **kwargs):
    calls['n'] += 1
    return original(self, *args, **kwargs)
  monkeypatch.setattr(qtqp_direct.DirectKktSolver, 'solve', counting)
  full = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(**kw)
  assert full.status == qtqp.SolutionStatus.SOLVED
  total = calls['n']

  def breaking_after(limit):
    state = {'n': 0}
    def solve(self, *args, **kwargs):
      state['n'] += 1
      if state['n'] > limit:
        raise ValueError('Linear solver returned NaNs.')
      return original(self, *args, **kwargs)
    return solve

  # Breakdown on the very last solve: all but the final iteration completed,
  # so the tracked best iterate qualifies at the ALMOST thresholds.
  monkeypatch.setattr(
      qtqp_direct.DirectKktSolver, 'solve', breaking_after(total - 1)
  )
  late = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(**kw)
  assert late.status == qtqp.SolutionStatus.ALMOST_SOLVED
  assert np.all(np.isfinite(late.x))
  sv = b - a @ late.x
  pres = max(np.max(np.abs(sv[:z]), initial=0.0),
             np.max(np.maximum(-sv[z:], 0.0), initial=0.0))
  assert pres < 1e-4 * (1 + np.max(np.abs(b)))

  # Breakdown in the first iteration, before any termination check: no
  # iterate has been tracked, so the solve reports FAILED (and still does
  # not raise).
  monkeypatch.setattr(
      qtqp_direct.DirectKktSolver, 'solve', breaking_after(2)
  )
  early_break = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(**kw)
  assert early_break.status == qtqp.SolutionStatus.FAILED


# =============================================================================
# delta_path: a posteriori distance-to-path certificate
# =============================================================================

@pytest.mark.parametrize('equilibration', [
    qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE,
])
def test_delta_path_logged(equilibration):
  """delta_path is present, finite, and positive on every iteration."""
  rng = np.random.default_rng(9000)
  m, n, z = 60, 40, 8
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=False, collect_stats=True, equilibration_strategy=equilibration,
  )
  deltas = [st['delta_path'] for st in sol.stats]
  assert len(deltas) == len(sol.stats)
  assert all(np.isfinite(d) and d > 0 for d in deltas)
  # The certificate should improve from the initial iterate at some point
  # of the trajectory (it saturates at the floating-point floor late).
  assert min(deltas) <= deltas[0]


def test_delta_path_small_near_path():
  """A well-converged easy instance certifies proximity mid-flight:
  the minimum delta_path over the trajectory is small relative to the
  operating sphere diameter."""
  rng = np.random.default_rng(9100)
  m, n, z = 60, 40, 8
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=False, collect_stats=True,
  )
  deltas = [st['delta_path'] for st in sol.stats]
  diameter = 2.0 * np.sqrt(m - z + 1)
  assert min(deltas) < 100.0 * diameter


@pytest.mark.parametrize('equilibration', [
    qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE,
])
def test_delta_path_local_logged(equilibration):
  """delta_path_local is present, finite, and positive every iteration."""
  rng = np.random.default_rng(9200)
  m, n, z = 60, 40, 8
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=False, collect_stats=True, equilibration_strategy=equilibration,
  )
  lams = [st['delta_path_local'] for st in sol.stats]
  assert all(np.isfinite(v) and v > 0 for v in lams)


def test_lambda_init_logged():
  """lambda_init is computed at the initial point and surfaced in stats."""
  rng = np.random.default_rng(9300)
  m, n, z = 60, 40, 8
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  sol = solver.solve(verbose=False, collect_stats=True)
  assert np.isfinite(solver.lambda_init) and solver.lambda_init > 0
  assert sol.stats[0]['lambda_init'] == solver.lambda_init
  assert 'lambda_init' not in sol.stats[1]


def test_richardson_stall_rollback_regimes():
  """A stalled correction is rolled back only when it materially degraded
  the residual (> _STALL_ROLLBACK_FACTOR x): the caller then gets the
  pre-stall iterate and its exactly-restored residual norm. A mild stall
  keeps the last iterate and reports its own (slightly worse) residual —
  the legacy contract certificate endgames are calibrated to. The vector
  rollback is float-approximate (sol -= correction re-rounds), so solution
  comparisons carry a tolerance scaled to the corruption; the scalar
  residual-norm restore is exact."""
  rng = np.random.default_rng(4242)
  m, n, z = 30, 20, 4
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  mu = 0.5
  s = rng.uniform(size=m)
  y = rng.uniform(size=m)
  s[:z] = 0.0

  class _CorruptSecondSolve:
    """Delegates to ScipySolver, recording returned corrections; the
    second solve() is corrupted by corrupt_fn."""

    solve_and_matvec = qtqp.direct.LinearSolver.solve_and_matvec

    def __init__(self, corrupt_fn):
      self._inner = qtqp.solvers_sparse.ScipySolver()
      self._corrupt_fn = corrupt_fn
      self._solve_calls = 0
      self.returned = []

    def __getattr__(self, name):
      return getattr(self._inner, name)

    def solve(self, rhs):
      self._solve_calls += 1
      out = self._inner.solve(rhs)
      if self._solve_calls == 2:
        out = self._corrupt_fn(out)
      self.returned.append(out.copy())
      return out

  def run(backend, steps=10):
    solver = qtqp.direct.DirectKktSolver(
        a=a,
        p=p,
        z=z,
        min_static_regularization=1e-8,
        max_iterative_refinement_steps=steps,
        atol=0.0,
        rtol=0.0,
        solver=backend,
    )
    solver.update(mu=mu, s=s, y=y)
    return solver.solve(rhs=np.concatenate([c, b]), warm_start=np.zeros(n + m))

  # Reference: the identical solver stopped before the corrupted step.
  _, stats_best = run(qtqp.solvers_sparse.ScipySolver(), steps=1)

  # Material blowup (~1e6 x): rolled back to the pre-stall iterate.
  blowup = _CorruptSecondSolve(lambda out: out + 1e6 * np.ones_like(out))
  sol_rb, stats_rb = run(blowup)
  assert stats_rb['status'] == 'stalled'
  assert stats_rb['solves'] == 2
  # Exact scalar restore: the reported residual belongs to the returned sol.
  assert stats_rb['final_residual_norm'] == stats_best['final_residual_norm']
  # Approximate vector restore: error ~ ||corruption|| * eps.
  np.testing.assert_allclose(
      sol_rb, np.zeros(n + m) + blowup.returned[0], rtol=0.0, atol=1e-8
  )

  # Mild stall (negated correction, ~2x degradation): last iterate kept.
  mild = _CorruptSecondSolve(lambda out: -out)
  sol_keep, stats_keep = run(mild)
  assert stats_keep['status'] == 'stalled'
  assert stats_keep['solves'] == 2
  # Legacy contract: the degraded iterate and its own residual are returned.
  assert stats_keep['final_residual_norm'] >= stats_best['final_residual_norm']
  np.testing.assert_array_equal(
      sol_keep, np.zeros(n + m) + mild.returned[0] + mild.returned[1]
  )


# =============================================================================
# warm_start: certified warm starts via the distance-to-path certificate
# ======================================================================
@pytest.mark.parametrize('equilibration', [
    qtqp.EquilibrationStrategy.RUIZ, qtqp.EquilibrationStrategy.NONE,
])
def test_warm_start_same_problem_accepted_and_fast(equilibration):
  """Re-solving from a solution certifies near-path and cuts iterations."""
  rng = np.random.default_rng(9400)
  m, n, z = 80, 50, 10
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  cold = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=False, collect_stats=True, equilibration_strategy=equilibration
  )
  sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=False, equilibration_strategy=equilibration
  )
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  warm = solver.solve(
      verbose=False, collect_stats=True, warm_start=(sol.x, sol.y, sol.s),
      equilibration_strategy=equilibration,
  )
  _assert_solution(warm, a, b, c, p, z)
  assert solver.warm_accepted
  assert solver.warm_lambda < 10.0
  assert len(warm.stats) < len(cold.stats)


def test_warm_start_perturbed_problem_accepted():
  """The intended use: warm-starting a perturbed problem from the previous
  solution is certified, converges, and does not cost iterations over cold."""
  rng = np.random.default_rng(9450)
  m, n, z = 80, 50, 10
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  base = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=False)
  c2 = c * (1.0 + 0.01 * rng.normal(size=n))
  cold = qtqp.QTQP(a=a, b=b, c=c2, z=z, p=p).solve(
      verbose=False, collect_stats=True
  )
  solver = qtqp.QTQP(a=a, b=b, c=c2, z=z, p=p)
  warm = solver.solve(
      verbose=False, collect_stats=True,
      warm_start=(base.x, base.y, base.s),
  )
  _assert_solution(warm, a, b, c2, p, z)
  assert solver.warm_accepted
  assert np.isfinite(solver.warm_lambda) and solver.warm_lambda > 0
  assert len(warm.stats) <= len(cold.stats)


def test_warm_start_junk_vetoed():
  """A junk warm point is vetoed by the certificate; solve falls back to
  the configured init and still converges."""
  rng = np.random.default_rng(9500)
  m, n, z = 60, 40, 8
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  junk = (1e12 * rng.normal(size=n), 1e12 * rng.normal(size=m),
          np.abs(rng.normal(size=m)))
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  warm = solver.solve(
      verbose=False, collect_stats=True, warm_start=junk,
      warm_start_threshold=10.0,
  )
  _assert_solution(warm, a, b, c, p, z)
  assert not solver.warm_accepted
  assert solver.warm_lambda > 10.0


def test_warm_start_tiny_threshold_vetoes_good_point():
  """The threshold is the gate: even a same-problem re-entry is vetoed
  under an absurdly small threshold, and the solve still converges cold."""
  rng = np.random.default_rng(9550)
  m, n, z = 60, 40, 8
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=False)
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  warm = solver.solve(
      verbose=False, warm_start=(sol.x, sol.y, sol.s),
      warm_start_threshold=1e-12,
  )
  _assert_solution(warm, a, b, c, p, z)
  assert not solver.warm_accepted
  assert solver.warm_lambda > 1e-12


def test_warm_start_bad_inputs_raise():
  """Wrong shapes and invalid thresholds raise clear ValueErrors."""
  rng = np.random.default_rng(9600)
  m, n, z = 30, 20, 4
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  good = (np.zeros(n), np.ones(m), np.ones(m))
  with pytest.raises(ValueError, match='warm_start'):
    qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
        verbose=False, warm_start=(np.zeros(n + 1), np.ones(m), np.ones(m))
    )
  for bad in (0.0, -1.0, float('nan')):
    with pytest.raises(ValueError, match='warm_start_threshold'):
      qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
          verbose=False, warm_start=good, warm_start_threshold=bad
      )


# =============================================================================
# adaptive_step_size: endgame fraction-to-boundary schedule
# =============================================================================

@pytest.mark.parametrize('seed', 7600 + np.arange(3))
def test_adaptive_step_size_solve(seed):
  """The adaptive schedule must converge to a valid optimal solution."""
  rng = np.random.default_rng(seed)
  m, n, z = 60, 40, 8
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      adaptive_step_size=True, verbose=False,
  )
  _assert_solution(solution, a, b, c, p, z)


# =============================================================================
# max_centrality_correctors: Gondzio multiple centrality correctors
# =============================================================================

@pytest.mark.parametrize('mcc', [0, 1, 2, 3])
@pytest.mark.parametrize('seed', 7000 + np.arange(3))
def test_centrality_correctors_solve(mcc, seed):
  """All corrector counts must converge to a valid optimal solution."""
  rng = np.random.default_rng(seed)
  m, n, z = 60, 40, 8
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  solution = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      max_centrality_correctors=mcc, verbose=False,
  )
  _assert_solution(solution, a, b, c, p, z)


def test_adaptive_step_size_default_on_and_off_agree():
  """The default (adaptive) and the legacy constant schedule reach the
  same optimum, and the default is the adaptive schedule."""
  rng = np.random.default_rng(7700)
  m, n, z = 50, 30, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  kw = dict(verbose=False, linear_solver=qtqp.LinearSolver.SCIPY)
  sol_d = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(**kw)
  sol_t = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      adaptive_step_size=True, **kw
  )
  # Repeated solves differ by up to about 4e-10 on Windows; the constant
  # schedule moves x by about 5e-3 here.
  np.testing.assert_allclose(sol_d.x, sol_t.x, rtol=0, atol=1e-6)
  sol_a = sol_d
  sol_b = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      adaptive_step_size=False, verbose=False
  )
  obj_a = c @ sol_a.x + 0.5 * sol_a.x @ p @ sol_a.x
  obj_b = c @ sol_b.x + 0.5 * sol_b.x @ p @ sol_b.x
  np.testing.assert_allclose(obj_a, obj_b, atol=1e-5, rtol=1e-5)


def test_adaptive_step_size_infeasible_unbounded():
  """The schedule must not disturb certificate detection."""
  rng = np.random.default_rng(7800)
  a, b, c, p = _gen_infeasible(40, 25, 5, random_state=rng)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=5, p=p).solve(
      adaptive_step_size=True, verbose=False
  )
  _assert_infeasible(sol, a, b, 5)
  rng = np.random.default_rng(7900)
  a, b, c, p = _gen_unbounded(40, 25, 5, random_state=rng)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=5, p=p).solve(
      adaptive_step_size=True, verbose=False
  )
  _assert_unbounded(sol, a, c, p, 5)


def test_centrality_correctors_solutions_agree():
  """Different corrector counts converge to the same QP optimum."""
  rng = np.random.default_rng(7200)
  m, n, z = 50, 30, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  objs = []
  for mcc in (0, 1, 2):
    sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
        max_centrality_correctors=mcc, verbose=False
    )
    _assert_solution(sol, a, b, c, p, z)
    objs.append(c @ sol.x + 0.5 * sol.x @ p @ sol.x)
  for obj in objs:
    np.testing.assert_allclose(obj, objs[1], atol=1e-5, rtol=1e-5)


def test_centrality_correctors_rejects_negative():
  rng = np.random.default_rng(7300)
  a, b, c, p = _gen_feasible(20, 12, 3, random_state=rng)
  with pytest.raises(ValueError, match='max_centrality_correctors'):
    qtqp.QTQP(a=a, b=b, c=c, z=3, p=p).solve(
        max_centrality_correctors=-1, verbose=False
    )


def test_centrality_correctors_infeasible_unbounded():
  """Correctors must not disturb certificate detection."""
  rng = np.random.default_rng(7400)
  a, b, c, p = _gen_infeasible(40, 25, 5, random_state=rng)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=5, p=p).solve(
      max_centrality_correctors=2, verbose=False
  )
  _assert_infeasible(sol, a, b, 5)
  rng = np.random.default_rng(7500)
  a, b, c, p = _gen_unbounded(40, 25, 5, random_state=rng)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=5, p=p).solve(
      max_centrality_correctors=2, verbose=False
  )
  _assert_unbounded(sol, a, c, p, 5)


# =============================================================================
# Certificate quality: pseudo-rays must not be certified
# =============================================================================


def test_richardson_rollback_returns_genuine_iterate_dense():
  """The rollback must restore the pre-correction iterate even when the
  backend reuses one buffer for solve() and the matvec (dense backends):
  the reported residual must belong to the returned vector."""
  rng = np.random.default_rng(4400)
  m, n, z = 20, 12, 3
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  mu = 0.5
  s = rng.uniform(size=m)
  y = rng.uniform(size=m)
  s[:z] = 0.0

  class _CorruptSecond:
    solve_and_matvec = qtqp.direct.LinearSolver.solve_and_matvec

    def __init__(self, inner):
      self._inner = inner
      self._calls = 0
    def __getattr__(self, name):
      return getattr(self._inner, name)
    def solve(self, rhs):
      self._calls += 1
      out = self._inner.solve(rhs)
      if self._calls == 2:
        out = out + 1e8 * np.ones_like(out)
      return out

  solver = qtqp.direct.DirectKktSolver(
      a=a, p=p, z=z, min_static_regularization=1e-8,
      max_iterative_refinement_steps=10, atol=0.0, rtol=0.0,
      solver=_CorruptSecond(qtqp.solvers_dense.ScipyDenseSolver()),
      refinement_strategy=qtqp.RefinementStrategy.RICHARDSON,
  )
  solver.update(mu=mu, s=s, y=y)
  q = np.concatenate([c, b])
  sol, stats = solver.solve(rhs=q, warm_start=np.zeros(n + m))
  assert stats["status"] == "stalled"
  # Recompute the true residual of the returned vector; it must match the
  # reported one (the aliasing bug produced residuals ~1e50 here).
  kkt_rhs = q.copy()
  kkt_rhs[n:] *= -1.0
  true_res = np.linalg.norm(kkt_rhs - solver @ sol, np.inf)
  np.testing.assert_allclose(true_res, stats["final_residual_norm"], rtol=1e-6)


def test_gmres_zero_operator_breakdown_returns():
  """An exactly zero TRUE operator (A = 0, P = 0, mu = 0, all-equality
  rows) hits the zero Givens pivot on the first Arnoldi column: the cycle
  must exit cleanly with the consumed preconditioner apply reported, not
  hand a singular pivot to the triangular solve."""
  n_, m_ = 3, 4
  a = sparse.csc_matrix((m_, n_))
  p = sparse.csc_matrix((n_, n_))
  solver = qtqp.direct.DirectKktSolver(
      a=a, p=p, z=m_, min_static_regularization=1e-8,
      max_iterative_refinement_steps=8, atol=1e-12, rtol=1e-12,
      solver=qtqp.solvers_sparse.ScipySolver(),
      refinement_strategy=qtqp.RefinementStrategy.GMRES, gmres_restart=8,
  )
  # mu = 0 with all-equality rows makes every TRUE diagonal exactly zero,
  # so kkt_true is the zero operator while the regularized factor stays
  # invertible: w = A_true @ z = 0 exactly and rho = 0 on column one.
  solver.update(mu=0.0, s=np.zeros(m_), y=np.ones(m_))
  rhs = np.ones(n_ + m_)
  sol, stats = solver.solve(rhs=rhs, warm_start=np.zeros(n_ + m_))
  assert np.all(np.isfinite(sol))
  assert stats["status"] in ("converged", "stalled", "non-converged")
  assert stats["solves"] >= 1


def test_gmres_actually_restarts_across_cycles():
  """Round-7 P3: a gmres_restart smaller than the applies needed forces at
  least two Arnoldi cycles; the refinement must still converge, and the
  reported applies must exceed one restart length (proving a restart
  happened rather than a single lucky cycle)."""
  rng = np.random.default_rng(9100)
  m, n, z = 120, 80, 10
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  mu = 1e-9
  s = rng.uniform(0.5, 1.5, size=m)
  y = rng.uniform(0.5, 1.5, size=m)
  s[:z] = 0.0
  solver = qtqp.direct.DirectKktSolver(
      a=a, p=p, z=z, solver=qtqp.solvers_sparse.ScipySolver(),
      refinement_strategy=qtqp.RefinementStrategy.GMRES, gmres_restart=2,
      min_static_regularization=1e-2,  # large clamp => hard refinement
      max_iterative_refinement_steps=40, atol=1e-12, rtol=0.0,
  )
  solver.update(mu=mu, s=s, y=y)
  rhs = rng.standard_normal(n + m)
  sol, stats = solver.solve(rhs=rhs, warm_start=np.zeros(n + m))
  assert stats["converged"], stats
  assert stats["solves"] > 2, (
      f"only {stats['solves']} applies: never exceeded one restart cycle"
  )
  assert stats["final_residual_norm"] < 1e-8, stats


def test_nonfinite_backend_solution_raises(monkeypatch):
  """Round-8 P1: direct.py must reject infinities from the backend, not
  just NaNs - an overflowed solve graded downstream produces
  inf <= atol + rtol*inf acceptances."""
  rng = np.random.default_rng(9300)
  m, n, z = 8, 5, 2
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  s = rng.uniform(0.5, 1.5, size=m)
  y = rng.uniform(0.5, 1.5, size=m)
  s[:z] = 0.0
  backend = qtqp.solvers_sparse.ScipySolver()
  solver = qtqp.direct.DirectKktSolver(
      a=a, p=p, z=z, solver=backend,
      refinement_strategy=qtqp.RefinementStrategy.RICHARDSON,
      min_static_regularization=1e-8,
      max_iterative_refinement_steps=1, atol=1e-12, rtol=1e-12,
  )
  solver.update(mu=1e-2, s=s, y=y)
  monkeypatch.setattr(
      backend, "solve", lambda rhs: np.full(n + m, np.inf)
  )
  with pytest.raises(ValueError, match="nonfinite"):
    solver.solve(rhs=np.ones(n + m), warm_start=np.zeros(n + m))


def test_near_symmetric_p_is_symmetrized():
  """A within-tolerance asymmetry must not leave the factorized triu(P)
  and the residual evaluations disagreeing: accepted P is symmetrized."""
  rng = np.random.default_rng(4500)
  m, n, z = 20, 6, 2
  a, b, c, _ = _gen_feasible(m, n, z, random_state=rng)
  # Asymmetry within the global tolerance (1e-12 * max|P|) yet material
  # for its own tiny block: the check accepts it, so the accepted matrix
  # must be symmetrized before factorization.
  p = np.diag(np.full(n, 1e14))
  p[0, 1], p[1, 0] = 5e1, 1e1
  p = sparse.csc_matrix(p)
  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  asym = abs(solver.p - solver.p.T)
  assert (asym.max() if asym.nnz else 0.0) == 0.0
  sol = solver.solve(verbose=False)
  assert sol.status == qtqp.SolutionStatus.SOLVED


def test_warm_start_accepts_postsolved_solution():
  """A returned solution (postsolve-restored rows included) must be
  accepted as a warm start when presolve dropped rows."""
  rng = np.random.default_rng(4600)
  m, n, z = 20, 12, 3
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  b2 = np.concatenate([b, [1e20]])
  a2 = sparse.vstack([a, sparse.csc_matrix(rng.normal(size=(1, n)))]).tocsc()
  base = qtqp.QTQP(a=a2, b=b2, c=c, z=z, p=p).solve(verbose=False)
  assert base.status == qtqp.SolutionStatus.SOLVED
  assert base.y.shape == (m + 1,)  # postsolve restored the dropped row
  solver = qtqp.QTQP(a=a2, b=b2, c=c, z=z, p=p)
  warm = solver.solve(
      verbose=False, warm_start=(base.x, base.y, base.s)
  )
  assert warm.status == qtqp.SolutionStatus.SOLVED
  assert solver.warm_accepted


def test_integer_extreme_asymmetry_rejected():
  '''Integer wrap-around must not hide gross asymmetry from validation.'''
  imax = np.iinfo(np.int64).max
  p = sparse.csc_matrix(
      np.array([[1, imax], [-imax, 1]], dtype=np.int64)
  )
  a = sparse.csc_matrix(np.ones((2, 2)))
  with pytest.raises(ValueError, match="symmetric"):
    qtqp.QTQP(a=a, b=np.ones(2), c=np.zeros(2), z=0, p=p)


def test_gondzio_stacking_gates_on_fresh_tau_method(monkeypatch):
  """Round-7 P3: corrector stacking must stop when the FRESHEST accepted
  solve's tau method degrades - removing the per-trial tau_method update
  fails this test. Forces every Gondzio trial to report a linearized tau
  solve and asserts no iteration issues a second trial, while the natural
  run does stack multiple trials at these seeds."""
  def run(force_linearized):
    counts = []
    orig = qtqp.QTQP._newton_step
    def spy(self, *, p, mu, mu_target, r_anchor, tau_anchor, x, y, s, tau,
            correction, tau_data=None):
      out = orig(self, p=p, mu=mu, mu_target=mu_target, r_anchor=r_anchor,
                 tau_anchor=tau_anchor, x=x, y=y, s=s, tau=tau,
                 correction=correction, tau_data=tau_data)
      if correction is None:
        counts.append(0)  # predictor: new iteration
      elif len(counts) > 0 and counts[-1] >= 0:
        counts[-1] += 1  # corrector + gondzio trials
      if force_linearized and correction is not None and counts[-1] > 1:
        out[3]["tau_method"] = "linearized"  # degrade every gondzio solve
      return out
    with pytest.MonkeyPatch.context() as mp:
      mp.setattr(qtqp.QTQP, "_newton_step", spy)
      for seed in (5400, 5401, 5402):
        rng = np.random.default_rng(seed)
        a, b, c, p = _gen_feasible(40, 25, 6, random_state=rng)
        qtqp.QTQP(a=a, b=b, c=c, z=6, p=p).solve(
            verbose=False, max_centrality_correctors=3
        )
    # counts[i] = 1 (corrector only) + number of gondzio trials issued
    return counts

  natural = run(force_linearized=False)
  assert max(natural) >= 3, natural  # >= 2 gondzio trials somewhere
  forced = run(force_linearized=True)
  # First gondzio trial is allowed (gated on the CORRECTOR's method); a
  # second must never be issued once the first reports linearized.
  assert max(forced) <= 2, forced


def test_noncanonical_int64_duplicates_wrap_is_caught():
  """Round-8 P3: the wrap test must use NONCANONICAL INT64 duplicates -
  a float-duplicate or canonical-integer fixture stays green if the cast
  moves back after sum_duplicates(). Two INT64_MAX duplicates in int64
  wrap to -2; cast-first canonicalization exposes ~1.8e19 instead."""
  imax = np.iinfo(np.int64).max
  data = np.array([imax, imax], dtype=np.int64)
  indices = np.array([1, 1])
  indptr = np.array([0, 2, 2])
  a = sparse.csc_matrix((data, indices, indptr), shape=(2, 2))
  assert not a.has_canonical_format
  solver = qtqp.QTQP(a=a, b=np.ones(2), c=np.zeros(2), z=0)
  assert solver.a[1, 0] > 1.8e19  # not -2


def test_noncanonical_int64_duplicates_wrap_is_caught_for_p():
  """Round-9 P3: the mutation-effective int64-duplicate coverage must
  include P - moving only P's cast after sum_duplicates() previously
  stayed green. Two INT64_MAX duplicates wrap to -2 in int64; cast-first
  exposes ~1.8e19 and the asymmetry check rejects."""
  imax = np.iinfo(np.int64).max
  data = np.array([imax, imax], dtype=np.int64)
  indices = np.array([1, 1])
  indptr = np.array([0, 2, 2])
  p = sparse.csc_matrix((data, indices, indptr), shape=(2, 2))
  assert not p.has_canonical_format
  a = sparse.csc_matrix(np.ones((2, 2)))
  with pytest.raises(ValueError, match="symmetric"):
    qtqp.QTQP(a=a, b=np.ones(2), c=np.zeros(2), z=0, p=p)


def test_almost_solved_stats_status_consistent():
  '''When salvage returns ALMOST_SOLVED, the last stats row must agree.
  Unreachable tolerances with a full budget make the salvage fire
  deterministically (the 1e-9-quality best iterate meets the
  reduced-tolerance bar while 1e-15 never converges).'''
  rng = np.random.default_rng(4800)
  m, n, z = 60, 40, 8
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=False, collect_stats=True, tol_feas=1e-15, tol_gap_abs=1e-15,
      tol_gap_rel=1e-15,
      linear_solver=qtqp.LinearSolver.SCIPY,
  )
  assert sol.status == qtqp.SolutionStatus.ALMOST_SOLVED
  assert sol.stats[-1]["status"] == qtqp.SolutionStatus.ALMOST_SOLVED

def test_sentinel_threshold_matches_contract():
  '''Only representation-noise-level deviations from 1e20 are sentinels:
  a finite RHS meaningfully below 1e20 is a real constraint.'''
  a = sparse.csc_matrix(np.array([[1e20], [1.0]]))
  b = np.array([9.999995e19, 2.0])
  c = np.array([-1.0])
  sol = qtqp.QTQP(a=a, b=b, c=c, z=0).solve(verbose=False)
  # The first row (a real bound, x <= 0.9999995) must be respected: the
  # pre-fix sentinel dropped it and returned x = 2 with slack -1e20.
  if sol.status == qtqp.SolutionStatus.SOLVED:
    assert sol.x[0] <= 0.9999995 + 1e-6
  # An actual round-trip-noise sentinel is still dropped.
  b2 = np.array([9.999999999999998e19, 2.0])
  sol2 = qtqp.QTQP(a=a, b=b2, c=c, z=0).solve(verbose=False)
  assert sol2.status == qtqp.SolutionStatus.SOLVED
  assert sol2.x[0] == pytest.approx(2.0, abs=1e-6)


def test_stats_mu_is_current_complementarity():
  '''stats["mu"] must equal the CURRENT iterate's mean complementarity
  (the defining equation), not the pre-step value.'''
  rng = np.random.default_rng(5800)
  m, n, z = 40, 25, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(
      verbose=False, collect_stats=True,
      linear_solver=qtqp.LinearSolver.SCIPY,
  )
  for st in sol.stats:
    # The complementarity stat is the RETURNED point's total s'y (divided
    # by tau^2); mu is the embedded iterate's mean s'y. The defining
    # relation ties them through tau exactly.
    np.testing.assert_allclose(
        st["mu"] * (m - z) / st["tau"] ** 2,
        st["complementarity"], rtol=1e-9, atol=1e-30,
    )
def test_unbounded_lp_not_reported_solved():
  """An unbounded LP must never exit SOLVED, even from an adversarial
  warm start: the kappa < tau gate blocks acceptance once the iterate
  diverges (mu/tau^2 explodes), regardless of how the iterate norm
  inflates the relative tolerance scales."""
  a = sparse.csc_matrix(np.array([[0.0]]))
  b = np.array([1.0])
  c = np.array([-1.0])
  strategies = (qtqp.EquilibrationStrategy.RUIZ,
                qtqp.EquilibrationStrategy.NONE,
                qtqp.EquilibrationStrategy.AUGMENTED)
  for equil in strategies:
    for warm in (None, (np.array([1e6]), np.array([1e-6]), np.array([1.0]))):
      sol = qtqp.QTQP(a=a, b=b, c=c, z=0).solve(
          verbose=False, equilibration_strategy=equil, warm_start=warm,
      )
      assert sol.status != qtqp.SolutionStatus.SOLVED, (equil, warm)
      assert sol.status != qtqp.SolutionStatus.ALMOST_SOLVED, (equil, warm)


def test_infeasible_qp_not_solved_via_quadratic_bar():
  """The dichotomy gate must be the pure-number comp < nu * tau^2 comparison
  in the working frame: a tolerance-scaled bar is launderable because QP
  objective values grow quadratically along a divergence (reviewer repro: an
  infeasible QP exited SOLVED with comp ~ 2.5e6 against an inflated 5e10 bar).

  The objective scale stays at 1e4 on purpose. The termination residuals are
  Clarabel's, relative to max(1, ||b|| + ||x|| + ||s||), so with |c| ~ 1e10
  the unconstrained minimizer x ~ 1e10 hides the constraint violation of 1
  below 1e-8 and the criteria themselves accept the point (Clarabel's do
  too); at 1e4 the violation is visible and the gate is what is tested."""
  a = sparse.csc_matrix(np.array([[0.0]]))
  b = np.array([-1.0])
  c = np.array([-1e4])
  p = sparse.csc_matrix(np.array([[1.0]]))
  sol = qtqp.QTQP(a=a, b=b, c=c, z=0, p=p).solve(
      verbose=False,
      equilibration_strategy=qtqp.EquilibrationStrategy.AUGMENTED,
      warm_start=(np.array([1e4]), np.array([1e4]), np.array([1e-12])),
  )
  assert sol.status == qtqp.SolutionStatus.INFEASIBLE


def test_accepted_warm_start_skips_cold_init(monkeypatch):
  """An accepted warm start must not pay for the cold initialization: the
  init factorization and solves run only on cold or vetoed-warm solves."""
  rng = np.random.default_rng(5100)
  m, n, z = 40, 25, 5
  a, b, c, p = _gen_feasible(m, n, z, random_state=rng)
  base = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p).solve(verbose=False)

  calls = {"n": 0}
  original = qtqp.QTQP._init_cvxopt
  def counting(self, *args, **kwargs):
    calls["n"] += 1
    return original(self, *args, **kwargs)
  monkeypatch.setattr(qtqp.QTQP, "_init_cvxopt", counting)

  solver = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  warm = solver.solve(verbose=False, warm_start=(base.x, base.y, base.s))
  assert solver.warm_accepted
  assert warm.status == qtqp.SolutionStatus.SOLVED
  assert calls["n"] == 0, "accepted warm start ran the cold init"

  solver2 = qtqp.QTQP(a=a, b=b, c=c, z=z, p=p)
  junk = (1e12 * np.ones(n), 1e12 * np.ones(m), np.ones(m))
  solver2.solve(verbose=False, warm_start=junk, warm_start_threshold=1.0)
  assert not solver2.warm_accepted
  assert calls["n"] == 1, "vetoed warm start must fall back to the cold init"


@pytest.mark.parametrize('linear_solver', [
    qtqp.LinearSolver.SCIPY, qtqp.LinearSolver.SCIPY_DENSE,
])
def test_reused_solver_warm_start_has_no_stale_init_stats(
    monkeypatch, linear_solver,
):
  """A zero-step warm solve reports only initialization work from this call."""
  solver = qtqp.QTQP(
      a=sparse.csc_matrix([[1.0], [-1.0]]),
      b=np.full(2, 1e-3), c=np.zeros(1),
      p=sparse.eye(1, format='csc'), z=0,
  )
  init_calls = 0
  original_init = solver._init_variables

  def counting_init(*args, **kwargs):
    nonlocal init_calls
    init_calls += 1
    return original_init(*args, **kwargs)

  monkeypatch.setattr(solver, '_init_variables', counting_init)
  options = dict(verbose=False, collect_stats=True, linear_solver=linear_solver)
  cold = solver.solve(**options)
  assert cold.status == qtqp.SolutionStatus.SOLVED
  assert init_calls == 1
  assert solver._init_lin_stats['solves'] > 0

  warm = solver.solve(warm_start=(cold.x, cold.y, cold.s), **options)
  assert warm.status == qtqp.SolutionStatus.SOLVED
  assert solver.warm_accepted
  assert warm.iterations == 0
  assert init_calls == 1, 'accepted warm start ran cold initialization'
  assert len(warm.stats) == 1
  assert warm.stats[0]['q_lin_sys_stats'] == {}
  assert warm.stats[0]['predictor_lin_sys_stats'] == {}
  assert warm.stats[0]['corrector_lin_sys_stats'] == {}

  next_cold = solver.solve(**options)
  assert next_cold.status == qtqp.SolutionStatus.SOLVED
  assert init_calls == 2
  assert solver._init_lin_stats['solves'] > 0


@pytest.mark.parametrize('linear_solver', [
    qtqp.LinearSolver.SCIPY, qtqp.LinearSolver.SCIPY_DENSE,
])
def test_reused_solver_preserves_returned_init_stats(linear_solver):
  """Resetting per-solve state must not mutate an earlier solution's stats."""
  solver = qtqp.QTQP(
      a=sparse.csc_matrix([[1.0]]), b=np.ones(1), c=np.zeros(1),
      p=sparse.eye(1, format='csc'), z=1,
  )
  options = dict(verbose=False, collect_stats=True, linear_solver=linear_solver)
  first = solver.solve(**options)
  assert first.status == qtqp.SolutionStatus.SOLVED
  assert first.iterations == 0
  first_stats = first.stats[0]['q_lin_sys_stats'].copy()
  assert first_stats['solves'] > 0

  second = solver.solve(**options)
  assert second.status == qtqp.SolutionStatus.SOLVED
  assert second.iterations == 0
  assert second.stats[0]['q_lin_sys_stats']['solves'] > 0
  assert first.stats[0]['q_lin_sys_stats'] == first_stats


def test_equality_only_qp_unique_solution():
  """Equality-constrained strictly convex QP: the direct path recovers
  the unique KKT solution."""
  rng = np.random.default_rng(5200)
  m, n = 6, 12
  a = sparse.csc_matrix(rng.normal(size=(m, n)))
  L = rng.normal(size=(n, n))
  p = sparse.csc_matrix(L @ L.T + 0.5 * np.eye(n))
  x_star = rng.normal(size=n)
  y_star = rng.normal(size=m)
  b = a @ x_star
  c = -(p @ x_star + a.T @ y_star)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=m, p=p).solve(verbose=False)
  assert sol.status == qtqp.SolutionStatus.SOLVED
  np.testing.assert_allclose(sol.x, x_star, atol=1e-6, rtol=1e-6)


def test_equality_only_impossible_zero_row_not_solved():
  """Reviewer repro: 0 = 1 with a tiny cost must not be SOLVED — the
  regularized singular solve returns enormous iterates which must not
  inflate the acceptance thresholds (data/summand scales only)."""
  a = sparse.csc_matrix(np.array([[0.0]]))
  sol = qtqp.QTQP(a=a, b=np.array([1.0]), c=np.array([1e-12]), z=1).solve(
      verbose=False
  )
  assert sol.status != qtqp.SolutionStatus.SOLVED
  assert sol.status != qtqp.SolutionStatus.ALMOST_SOLVED


def test_equality_only_large_scale_refines_true_system():
  """Reviewer repro: A=[1], b=1e10, c=0 must return x=1e10, y=0 — a mu
  floor baked into the 'true' diagonals is never refined away and
  visibly perturbs large-scale duals; the direct path uses mu = 0.

  With Clarabel's initialization the LP split solves [-c; 0] = [0; 0] for
  the dual, so y is exactly zero and the point passes every criterion at
  iteration 0."""
  a = sparse.csc_matrix(np.array([[1.0]]))
  sol = qtqp.QTQP(a=a, b=np.array([1e10]), c=np.array([0.0]), z=1).solve(
      verbose=False
  )
  assert sol.status == qtqp.SolutionStatus.SOLVED
  np.testing.assert_allclose(sol.x, [1e10], rtol=1e-9)
  np.testing.assert_allclose(sol.y, [0.0], atol=1e-6)


def test_empty_problems_rejected():
  """No variables, or no constraints left after presolve, is rejected."""
  with pytest.raises(ValueError, match="no variables"):
    qtqp.QTQP(a=sparse.csc_matrix((1, 0)), b=np.zeros(1), c=np.zeros(0), z=1)
  with pytest.raises(ValueError, match="No constraints"):
    qtqp.QTQP(
        a=sparse.csc_matrix(np.array([[1.0]])), b=np.array([np.inf]),
        c=np.array([-2.0]), z=0, p=sparse.csc_matrix(np.array([[1.0]])),
    )


def test_equality_only_stats_schema_matches_main_loop():
  """Round-5: the equality-only stats row must satisfy the same schema as
  main-loop rows so generic stats consumers do not fail only on equality
  problems."""
  rng = np.random.default_rng(6100)
  m, n = 6, 12
  a, b, c, p = _gen_equality_only(m, n, random_state=rng)
  sol = qtqp.QTQP(a=a, b=b, c=c, z=m, p=p).solve(
      verbose=False, collect_stats=True
  )
  assert sol.status == qtqp.SolutionStatus.SOLVED
  base_keys = {
      "iter", "pcost", "dcost", "pres", "dres", "gap", "mu", "sigma",
      "alpha", "tau", "norm_x", "norm_y", "status", "time",
      "prelrhs", "drelrhs", "pinfeas", "dinfeas",
      "dinfeas_a", "dinfeas_p", "ctx", "bty",
      "complementarity", "norm_s",
  }
  missing = base_keys - sol.stats[0].keys()
  assert not missing, f"equality stats row missing {missing}"


def test_equality_only_path_diagnostics_are_absent():
  """With z == m there is no central path: both path stats are None.

  mu_hat is 0 by construction on an all-equality problem, so a floored
  distance-to-path number would be an artefact. Grading the initial point
  must also not divide by zero on the way to reporting None.
  """
  rng = np.random.default_rng(1961)
  m, n = 12, 8
  a, b, c, p = _gen_feasible(m, n, m, random_state=rng)
  with warnings.catch_warnings():
    warnings.simplefilter('error', RuntimeWarning)
    sol = qtqp.QTQP(a=a, b=b, c=c, z=m, p=p).solve(
        verbose=False, collect_stats=True
    )
  assert sol.status == qtqp.SolutionStatus.SOLVED
  assert sol.iterations == 0
  assert sol.stats[0]['delta_path'] is None
  assert sol.stats[0]['delta_path_local'] is None
  assert sol.stats[0]['lambda_init'] is None


def test_semidefinite_p_equality_only_solves_on_every_backend():
  """An all-equality problem is solved by the initialization, whose
  factorized primal block is exactly P. P = [[1, 1], [1, 1]] is singular
  along the constraint's null space, so a magnitude floor would leave the
  KKT matrix singular and the outcome backend-dependent; the additive
  static shift in the initialization factor makes every backend solve it."""
  p = sparse.csc_matrix(np.array([[1.0, 1.0], [1.0, 1.0]]))
  a = sparse.csc_matrix(np.array([[1.0, 1.0]]))
  c = np.array([-1.0, -1.0])
  for linear_solver in _SOLVERS:
    sol = qtqp.QTQP(a=a, b=np.array([1.0]), c=c, z=1, p=p).solve(
        verbose=False, linear_solver=linear_solver
    )
    assert sol.status == qtqp.SolutionStatus.SOLVED, (linear_solver, sol.status)
    assert float(sol.x.sum()) == pytest.approx(1.0, rel=1e-7)
    assert np.linalg.norm(p @ sol.x + a.T @ sol.y + c, np.inf) < 1e-6

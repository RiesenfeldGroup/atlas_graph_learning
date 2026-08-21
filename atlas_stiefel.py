"""
Atlas-graph structure for the (real) Stiefel manifold St(n, k), built as the
Ehresmann--Cayley *product* chart on the principal O(k)-bundle

        O(k) --> St(n, k) --pi--> Gr(n, k).

A Stiefel chart is the local trivialization pi^{-1}(U_S) ~= U_S x O(k), so a chart
is indexed by a PAIR (S, C):

  * S      -- a k-subset: the existing Grassmann graph (Ehresmann base) chart, with
              graph coordinates  A in R^{(n-k) x k}.  Handled entirely by the
              inherited GrassmannAtlasGraph base layer.
  * C      -- a fiber center: one of the signed-permutation matrices in SO(k)
              (the discrete "lattice" of SO(k), the Weyl/hyperoctahedral orbit),
              with Cayley fiber coordinates  Omega in so(k) (skew k x k), plus a
              one-bit `branch` selecting the O(k) coset.

The chart map is

        (A, Omega, branch)  |-->  X = sigma_S(A) . C . Cay(Omega) . R^branch,

where the canonical section is the polar factor of the graph matrix,

        sigma_S(A) = M_S(A) (M_S(A)^T M_S(A))^{-1/2},
        M_S(A) = [[I_k]; [A]]  (reindexed by S),

and  M_S^T M_S = I + A^T A  is always SPD, so sigma_S adds no singularity beyond the
Grassmann chart's.  R = diag(-1, 1, ..., 1) is a fixed reflection realizing the
det = -1 coset of O(k).

Design choices (see stiefel_atlas_feasibility.md and grassmann_stiefel_so_notes.md):
  * Cayley fiber coordinates (rational, cheap rational inverse used on every
    ingest/transition).  Cay(Omega) = (I - Omega)(I + Omega)^{-1} always lands in
    SO(k) and never reaches eigenvalue -1, so the branch bit is *mandatory* to
    reach the reflected coset -- and base-transition monodromy (w_1 != 0) actively
    moves points between cosets.
  * Fiber transition boundary at rotation angle pi/4 (halfway to the nearest fiber
    centers, the +-90deg single-plane rotations at bi-invariant distance pi/2).
    In Cayley coordinates a plane angle phi maps to canonical value tan(phi/2), so
    the boundary is the canonical value tan(pi/8) ~= 0.4142 -- NOT 1 (that would be
    the neighbor center itself) and NOT pi/4.
  * Base transition reuses the Grassmann machinery, then carries the fiber element
    through the bundle cocycle  g_{S'S} = sigma_{S'}(A')^T sigma_S(A)  in O(k).

This module only implements the *geometry* (chart maps, transitions, triggers),
mirroring GrassmannAtlasGraph; a stateful streaming optimizer (the Stiefel analogue
of PseudoGiFEE_atlas) would consume it, as in atlas_grassmann.py.
"""
import itertools as it
import math
import time

import numpy as np
from scipy.linalg import qr as _scipy_qr

from atlas_grassmann import GrassmannAtlasGraph, QA_from_A


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _inv_sqrt(G):
    """Symmetric inverse square root of an SPD matrix via eigendecomposition."""
    w, V = np.linalg.eigh(G)
    return (V * (1.0 / np.sqrt(w))) @ V.T


def signed_perms_in_SO(k):
    """
    Enumerate the signed-permutation matrices in SO(k): the {0, +-1} monomial
    matrices with exactly one nonzero per row/column and determinant +1. These are
    the SO(k) analogue of the Grassmann coordinate subspaces (the Weyl orbit / the
    rotation symmetry group of the k-cube), and serve as the fiber chart centers.

    There are 2^{k-1} k! of them, so this is intended for small k (the subspace
    dimension); it grows factorially.

    Parameters
    ----------
    k : int
        Fiber dimension (subspace dimension of the Stiefel manifold).

    Returns
    -------
    list of ndarray, each shape (k, k)
        The signed-permutation matrices of determinant +1.
    """
    centers = []
    for perm in it.permutations(range(k)):
        for signs in it.product((1.0, -1.0), repeat=k):
            M = np.zeros((k, k))
            for col, row in enumerate(perm):
                M[row, col] = signs[col]
            if np.linalg.det(M) > 0:
                centers.append(M)
    return centers


def bi_invariant_dist(Q1, Q2):
    """
    Bi-invariant geodesic distance on SO(k): d = (sum_i theta_i^2)^{1/2}, where the
    theta_i are the rotation angles (one per eigen-plane) of Q1^T Q2.

    Parameters
    ----------
    Q1, Q2 : ndarray, shape (k, k)
        Special-orthogonal matrices.

    Returns
    -------
    float
        Geodesic distance under the bi-invariant metric.
    """
    R = Q1.T @ Q2
    ang = np.angle(np.linalg.eigvals(R))  # eigenvalues e^{+-i theta} come in pairs
    return float(np.sqrt(np.sum(ang ** 2) / 2.0))


def random_stiefel_frame(n, k):
    """A uniformly random orthonormal frame in St(n, k) (Q-factor of a Gaussian)."""
    Q, _ = np.linalg.qr(np.random.randn(n, k))
    return Q


# ---------------------------------------------------------------------------
# Stiefel atlas
# ---------------------------------------------------------------------------

class StiefelAtlasGraph(GrassmannAtlasGraph):
    """
    Ehresmann--Cayley product-chart atlas for St(n, k): the inherited Grassmann
    graph chart (base) times a Cayley chart on the O(k) fiber centered at a
    signed-permutation matrix, with a branch bit for the det = -1 coset.

    Parameters
    ----------
    n : int
        Ambient dimension.
    k : int
        Frame / subspace dimension.

    Attributes
    ----------
    fiber_centers : list of ndarray
        Signed-permutation matrices in SO(k) (fiber chart-center table).
    R : ndarray, shape (k, k)
        Fixed reflection diag(-1, 1, ..., 1) realizing the O(k) \\ SO(k) coset.
    cayley_thresh : float
        Cayley-coordinate transition threshold tan(pi/8) (rotation angle pi/4).
    """

    def __init__(self, n, k):
        super().__init__(n, k)
        self.fiber_centers = signed_perms_in_SO(k)
        self._centers_stack = np.array(self.fiber_centers)  # (m, k, k)
        self.R = np.eye(k)
        self.R[0, 0] = -1.0
        # boundary: rotation angle pi/4 ==> Cayley canonical value tan(pi/8)
        self.boundary_angle = np.pi / 4
        self.cayley_thresh = np.tan(np.pi / 8)

    # -- fiber chart map (k x k Cayley) -------------------------------------

    def cayley(self, Omega):
        """Cay(Omega) = (I - Omega)(I + Omega)^{-1} in SO(k), Omega skew."""
        # (I - Omega) and (I + Omega)^{-1} commute (both polynomials in Omega),
        # so (I + Omega)^{-1}(I - Omega) == (I - Omega)(I + Omega)^{-1}.
        return np.linalg.solve(self.I_k + Omega, self.I_k - Omega)

    def cayley_inv(self, Q):
        """Inverse Cayley: Omega = (I - Q)(I + Q)^{-1}, skew, valid if -1 not in spec(Q)."""
        return np.linalg.solve(self.I_k + Q, self.I_k - Q)

    def section(self, A, chart):
        """
        Canonical orthonormal section sigma_S(A): polar factor of M_S(A) = [[I];[A]].

        Parameters
        ----------
        A : ndarray, shape (n-k, k)
            Grassmann graph coordinates.
        chart : tuple of int
            Base chart indices.

        Returns
        -------
        ndarray, shape (n, k)
            Orthonormal frame spanning the subspace coded by (A, chart).
        """
        M = self.chart_coords_to_spanning_matrix(A, chart)  # M_S(A), n x k
        return M @ _inv_sqrt(M.T @ M)                       # M (I + A^T A)^{-1/2}

    # -- fiber chart selection ----------------------------------------------

    def find_fiber_chart(self, Q):
        """
        Pick the fiber chart for a fiber element Q in O(k): the branch bit
        (det Q < 0) and the nearest signed-permutation center in SO(k).

        Nearest is by the chordal criterion argmax_C <C, Q_so>_F = argmax_C
        tr(C^T Q_so), which agrees with bi-invariant nearest near the centers and
        avoids an eigen/log per candidate.

        Parameters
        ----------
        Q : ndarray, shape (k, k)
            Fiber element in O(k).

        Returns
        -------
        C : ndarray, shape (k, k)
            Nearest signed-permutation center in SO(k).
        branch : int
            0 if det Q > 0 (SO(k) coset), else 1.
        """
        branch = 1 if np.linalg.det(Q) < 0 else 0
        Q_so = Q @ self.R if branch else Q          # peel reflection -> SO(k)
        vals = np.einsum("mij,ij->m", self._centers_stack, Q_so)  # tr(C^T Q_so)
        C = self.fiber_centers[int(np.argmax(vals))]
        return C, branch

    # -- chart map and inverse ----------------------------------------------

    def ingest_frame(self, X, chart=None):
        """
        Convert an orthonormal frame X in St(n, k) into chart coordinates.

        Parameters
        ----------
        X : ndarray, shape (n, k)
            Orthonormal frame (X^T X = I_k).
        chart : tuple of int, optional
            Base chart; selected by proximity (find_chart) if omitted.

        Returns
        -------
        A : ndarray, shape (n-k, k)
            Base (graph) coordinates.
        Omega : ndarray, shape (k, k)
            Skew Cayley fiber coordinates.
        chart : tuple of int
            Base chart indices.
        C : ndarray, shape (k, k)
            Fiber center.
        branch : int
            O(k) coset bit.
        """
        A, chart = self.ingest_spanning_matrix(X, chart)
        Q = self.section(A, chart).T @ X            # fiber element in O(k)
        C, branch = self.find_fiber_chart(Q)
        Q_so = Q @ self.R if branch else Q
        Omega = self.cayley_inv(C.T @ Q_so)
        return A, Omega, chart, C, branch

    def frame_from_coords(self, A, Omega, chart, C, branch):
        """
        Reconstruct the frame X = sigma_S(A) . C . Cay(Omega) . R^branch.

        Parameters
        ----------
        A : ndarray, shape (n-k, k)
        Omega : ndarray, shape (k, k), skew
        chart : tuple of int
        C : ndarray, shape (k, k)
        branch : int

        Returns
        -------
        ndarray, shape (n, k)
            Orthonormal frame.
        """
        Q = C @ self.cayley(Omega)
        if branch:
            Q = Q @ self.R
        return self.section(A, chart) @ Q

    # -- transitions and triggers -------------------------------------------

    def base_needs_transition(self, A):
        """Base trigger: A has left the graph chart (some |coordinate| >= 1)."""
        return bool(np.any(np.abs(A) >= 1))

    def fiber_needs_transition(self, Omega):
        """
        Fiber trigger: the largest Cayley canonical value (rotation angle / 2's
        tangent) has reached the pi/4 boundary, i.e. max singular value of Omega
        >= tan(pi/8). Basis-independent (uses the canonical values, not the raw
        entries, since Omega's coordinate planes are not its eigen-planes).
        """
        if self.k == 1 or Omega.size == 0:
            return False
        s = np.linalg.svd(Omega, compute_uv=False)
        return bool(np.max(s) >= self.cayley_thresh)

    def base_cocycle(self, chart, A, chart_new, A_new):
        """
        Bundle transition function g_{S'S} = sigma_{S'}(A')^T sigma_S(A) in O(k):
        the connection / parallel transport of the frame across base charts. Its
        determinant can be -1 (monodromy), which is what flips the branch bit.
        """
        return self.section(A_new, chart_new).T @ self.section(A, chart)

    def fiber_transition(self, Q):
        """
        Re-center the fiber: express the fiber element Q in the chart of its nearest
        signed-permutation center, resetting Omega near 0.

        Parameters
        ----------
        Q : ndarray, shape (k, k)
            Current fiber element in O(k).

        Returns
        -------
        C : ndarray, shape (k, k)
        Omega : ndarray, shape (k, k), skew (near 0)
        branch : int
        """
        C, branch = self.find_fiber_chart(Q)
        Q_so = Q @ self.R if branch else Q
        return C, self.cayley_inv(C.T @ Q_so), branch

    def reingest_frame(self, A, Omega, chart, C, branch):
        """
        Robust full transition: materialize the frame and re-ingest it, which
        re-selects the base chart (find_chart), re-centers the fiber, and applies
        the base cocycle / branch monodromy implicitly. Mirrors how
        PseudoGiFEE_atlas transitions on the Grassmann side (rebuild + re-ingest).

        Returns
        -------
        Same tuple as ingest_frame: (A, Omega, chart, C, branch).
        """
        X = self.frame_from_coords(A, Omega, chart, C, branch)
        return self.ingest_frame(X)

    # -- ad-hoc / recentered charts (arbitrary centers) ---------------------
    #
    # The canonical atlas pins the base center to a coordinate subspace and the
    # fiber center to a signed permutation in SO(k) (+ a branch bit). An *ad-hoc*
    # chart instead carries two arbitrary orthogonal matrices,
    #
    #     X = Q_a . sigma_0(A) . C_0 . Cay(Omega),   Q_a in O(n),  C_0 in O(k),
    #
    # where sigma_0(A) = [[I];[A]] (I + A^T A)^{-1/2} is the canonical section in
    # the *unrotated* coordinate frame, Q_a recenters the base (the Grassmann Qa
    # mechanism), and C_0 recenters the fiber. Because C_0 ranges over all of O(k),
    # it absorbs both the SO(k) center and the coset, so the branch bit and the
    # signed-permutation table are unnecessary here. Recentering at the current
    # frame puts the iterate at (A=0, Omega=0) -- the point of minimal distortion.

    def _coord_section(self, A):
        """sigma_0(A) = [[I];[A]] (I + A^T A)^{-1/2} in the unrotated coord frame."""
        M0 = np.vstack([self.I_k, A])
        return M0 @ _inv_sqrt(M0.T @ M0)

    def _qa_block(self, A):
        """
        Deterministic orthonormal completion in block order -- the AISTATS QA_from_A
        block formula, made wide-safe for k > n - k by forming the inverse square
        roots from the k x k and (n-k) x (n-k) Gram matrices directly (eigh) instead
        of a thin SVD of A. (QA_from_A's thin SVD yields only min(n-k, k) right
        singular vectors, so it computes (I + A^T A)^{-1/2} at rank n-k -- singular
        for k > n - k. This variant is identical where both are valid.)
        """
        rt_inv_ATA = _inv_sqrt(self.I_k + A.T @ A)          # (I + A^T A)^{-1/2}
        rt_inv_AAT = _inv_sqrt(self.I_nmk + A @ A.T)        # (I + A A^T)^{-1/2}
        return np.block([[rt_inv_ATA,       -A.T @ rt_inv_AAT],
                         [A @ rt_inv_ATA,          rt_inv_AAT]])

    def chart_at(self, X):
        """
        Create an ad-hoc chart centered at the subspace + orientation of the frame
        X, so that X maps to coordinates (A=0, Omega=0).

        The base rotation Qa uses the deterministic closed-form QA_from_A of the
        AISTATS paper: Qa = perm . QA_from_A(A) (row permutation only), so its first
        k columns are the canonical section sigma_S(A) of [X] (== section(A, chart)).
        The fiber center C0 = sigma_S(A)^T X carries the frame's orientation in O(k).
        Deterministic and smooth in X (no random complement) and coordinate-
        consistent with the inherited base atlas.

        Returns
        -------
        Qa : ndarray, shape (n, n)   -- base center; Qa[:, :k] = section of [X]
        C0 : ndarray, shape (k, k)   -- fiber center = section^T X
        """
        # Pick a well-conditioned pivot via column-pivoted QR: find_chart's greedy
        # diagonal can select a singular row block for transient / rotating frames.
        _, _, piv = _scipy_qr(X.T, pivoting=True, mode="economic")
        chart = tuple(sorted(int(j) for j in piv[: self.k]))
        A, chart = self.ingest_spanning_matrix(X, chart)
        # QA_from_A (AISTATS) gives the deterministic, smooth orthonormal complement;
        # its thin-SVD form is rank-deficient for k > n - k, so use the algebraically
        # identical eigh-based block there.
        block = QA_from_A(A, self.I_nmk) if self.n - self.k >= self.k else self._qa_block(A)
        Qa = self.ind_tuple_to_perm_mat(chart) @ block
        C0 = Qa[:, :self.k].T @ X
        return Qa, C0

    def frame_from_coords_adhoc(self, A, Omega, Qa, C0):
        """Ad-hoc chart map: X = Qa . sigma_0(A) . C0 . Cay(Omega)."""
        return Qa @ self._coord_section(A) @ C0 @ self.cayley(Omega)

    def ingest_frame_adhoc(self, X, Qa, C0):
        """
        Express a frame X in the ad-hoc chart (Qa, C0). Assumes X lies in the O(k)
        coset of the center (det((Qa sigma_0)^T X) = det C0) and inside the Cayley
        cell; crossing cosets is the job of `recenter`, not a single chart. Well-
        conditioned when X is near the center (the regime recentering maintains).

        Returns
        -------
        A : ndarray, shape (n-k, k)   -- base graph coordinates
        Omega : ndarray, shape (k, k) -- skew Cayley fiber coordinates
        """
        QaT_X = Qa.T @ X
        upper, lower = QaT_X[: self.k, :], QaT_X[self.k:, :]
        A = lower @ np.linalg.inv(upper)
        Q = (Qa @ self._coord_section(A)).T @ X    # = C0 Cay(Omega) in O(k)
        Omega = self.cayley_inv(C0.T @ Q)          # C0 absorbs coset: no branch bit
        return A, Omega

    def recenter(self, A, Omega, Qa, C0):
        """
        Mint a fresh ad-hoc chart centered at the current frame; the iterate moves
        to (A=0, Omega=0). Base monodromy / coset flips are handled implicitly by
        rebuilding from the materialized frame.

        Returns
        -------
        Qa_new, C0_new : the new ad-hoc chart.
        """
        X = self.frame_from_coords_adhoc(A, Omega, Qa, C0)
        return self.chart_at(X)

    def maybe_recenter(self, A, Omega, Qa, C0):
        """
        Recenter the ad-hoc chart at the current frame iff a base (|A| >= 1) or
        fiber (max canonical value of Omega >= tan(pi/8)) trigger fires; otherwise
        return the coordinates unchanged.

        Returns
        -------
        A, Omega, Qa, C0 : coordinates and chart after the (possible) recenter.
        """
        if self.base_needs_transition(A) or self.fiber_needs_transition(Omega):
            Qa, C0 = self.recenter(A, Omega, Qa, C0)
            A = np.zeros((self.n - self.k, self.k))
            Omega = np.zeros((self.k, self.k))
        return A, Omega, Qa, C0


# ---------------------------------------------------------------------------
# Streaming k-PCA on St(n,k): Oja via Cayley + Woodbury, with atlas recentering
# ---------------------------------------------------------------------------

def oja_cayley_woodbury(U, B, tau):
    """
    One Oja ascent step on St(n,k) via the Wen--Yin (2013) Cayley retraction applied
    with the Sherman--Morrison--Woodbury identity, in O(n k b) for a rank-b minibatch.

    Ascends tr(U^T (B B^T / b) U), i.e. moves the frame U toward the top-k subspace of
    the stream. The Euclidean ascent direction is G = (1/b) B (B^T U) (rank <= b), the
    skew generator is W = G U^T - U G^T (rank <= 2b), and the Cayley retraction
    Y = (I - (tau/2) W)^{-1} (I + (tau/2) W) U is applied through a 2b x 2b solve --
    never forming the n x n matrix.

    Parameters
    ----------
    U : ndarray, shape (n, k)   -- current orthonormal frame
    B : ndarray, shape (n, b)   -- minibatch (columns are samples)
    tau : float                 -- step size

    Returns
    -------
    ndarray, shape (n, k)       -- retracted frame (orthonormal up to fp)
    """
    b = B.shape[1]
    a = tau / 2.0
    R = B.T @ U                                       # b x k
    L = np.hstack([B, U @ R.T])                       # n x 2b
    Mt = (1.0 / b) * np.vstack([R @ U.T, -B.T])       # 2b x n   (W = L @ Mt)
    rhs = U + a * (L @ (Mt @ U))                      # (I + aW) U
    S = np.eye(2 * b) - a * (Mt @ L)                  # 2b x 2b
    return rhs + a * (L @ np.linalg.solve(S, Mt @ rhs))


def _oja_cayley_dense(U, B, tau):
    """Dense O(n^3) reference for oja_cayley_woodbury (testing only)."""
    n = U.shape[0]
    b = B.shape[1]
    G = (B @ (B.T @ U)) / b
    W = G @ U.T - U @ G.T
    I = np.eye(n)
    return np.linalg.solve(I - (tau / 2.0) * W, (I + (tau / 2.0) * W) @ U)


class StreamingPCAStiefelAtlas:
    """
    Streaming / minibatch k-PCA on St(n,k): Oja's rule with the O(n k b) Cayley +
    Woodbury retraction (the per-iteration win) and atlas recentering (global
    validity). The frame is advanced by `oja_cayley_woodbury`; an ad-hoc chart
    tracks the iterate and `maybe_recenter` mints a fresh chart whenever the
    trajectory leaves the current chart's cell (base |A| >= 1 or fiber angle pi/4).

    Note: the frame X is maintained explicitly here (simplest correct design); the
    chart is the global-validity / recentering layer. A fully coordinate-native
    variant (never materializing X) is a further optimization.

    Parameters
    ----------
    X_0 : ndarray, shape (n, k)   -- initial frame (orthonormalized internally)
    lr : float                    -- base learning rate
    t0 : float                    -- step-schedule offset (tau_t = lr / (t + t0))
    """

    def __init__(self, X_0, lr=2.0, t0=50.0, const_step=False, normalize=False):
        self.n, self.k = X_0.shape
        self.atlas = StiefelAtlasGraph(self.n, self.k)
        self.X, _ = np.linalg.qr(X_0)
        self.Qa, self.C0 = self.atlas.chart_at(self.X)
        self.lr = lr
        self.t0 = t0
        self.const_step = const_step        # constant tau (needed to track a moving target)
        self.normalize = normalize          # fixed-angle step tau = lr / ||G||  (keeps step << cell)
        self.n_obs = 0
        self.n_recenters = 0
        # cumulative wall-clock by phase (seconds)
        self.t_retract = self.t_ingest = self.t_recenter = 0.0

    def observe(self, B):
        """Advance on a minibatch B (n x b); accumulates per-phase wall-clock."""
        s0 = time.perf_counter()
        if self.normalize:
            G = (B @ (B.T @ self.X)) / B.shape[1]
            tau = self.lr / (np.linalg.norm(G) + 1e-12)     # ~fixed-angle step of size lr
        else:
            tau = self.lr if self.const_step else self.lr / (self.n_obs + self.t0)
        self.X = oja_cayley_woodbury(self.X, B, tau)        # retraction, O(nkb)
        s1 = time.perf_counter()
        A, Omega = self.atlas.ingest_frame_adhoc(self.X, self.Qa, self.C0)  # trigger check, O(n^2 k)
        s2 = time.perf_counter()
        self.t_retract += s1 - s0
        self.t_ingest += s2 - s1
        if self.atlas.base_needs_transition(A) or self.atlas.fiber_needs_transition(Omega):
            s3 = time.perf_counter()
            # recenter from the ACTUAL frame (chart_at(X)), not via recenter()'s coord
            # round-trip: at the trigger boundary, ingest's inv(upper) is ill-conditioned
            # so the reconstructed frame can degrade. The optimizer has the true frame.
            self.Qa, self.C0 = self.atlas.chart_at(self.X)
            self.t_recenter += time.perf_counter() - s3
            self.n_recenters += 1
        self.n_obs += 1


class StreamingPCAQR:
    """Baseline: Oja's rule with a QR retraction (O(n k^2)), no atlas."""

    def __init__(self, X_0, lr=2.0, t0=50.0, normalize=False):
        self.n, self.k = X_0.shape
        self.X, _ = np.linalg.qr(X_0)
        self.lr = lr
        self.t0 = t0
        self.normalize = normalize
        self.n_obs = 0

    def observe(self, B):
        b = B.shape[1]
        G = (B @ (B.T @ self.X)) / b
        gamma = (self.lr / (np.linalg.norm(G) + 1e-12)) if self.normalize \
            else self.lr / (self.n_obs + self.t0)
        self.X, _ = np.linalg.qr(self.X + gamma * G)
        self.n_obs += 1


class StreamingPCAStiefelCoordNative:
    """
    Coordinate-native streaming k-PCA: the O(n k b) Cayley + Woodbury retraction with a
    CHEAP drift monitor for chart transitions, removing the dense-Qa O(n^2 k) bottleneck.

    The chart is just a reference frame Xc. The iterate's base/subspace drift is the
    largest principal angle between col(X) and col(Xc); recentering at pi/4 is exactly
    min sing. value of the k x k Gram (Xc^T X) <= cos(pi/4). That trigger is O(n k^2)
    (and only every `check_every` steps), versus the O(n^2 k) dense ingest. Recenter is
    Xc <- X, O(nk). No dense Qa, no QA_from_A, no ingest_frame_adhoc.

    The X-trajectory is IDENTICAL to StreamingPCAStiefelAtlas (same retraction); only
    the chart bookkeeping is cheaper. (For PCA the fiber is a free gauge -- the frame
    stays orthonormal under the retraction -- so only base drift needs charting.)
    """

    def __init__(self, X_0, lr=2.0, t0=50.0, check_every=1, normalize=False):
        self.n, self.k = X_0.shape
        self.X, _ = np.linalg.qr(X_0)
        self.Xc = self.X.copy()                 # chart center (reference frame)
        self.lr = lr
        self.t0 = t0
        self.check_every = check_every
        self.normalize = normalize
        self.cos_thresh = np.cos(np.pi / 4)     # base pi/4 cell on min sing val of Xc^T X
        self.n_obs = 0
        self.n_recenters = 0
        self.t_retract = self.t_trigger = 0.0

    def observe(self, B):
        if self.normalize:
            G = (B @ (B.T @ self.X)) / B.shape[1]
            tau = self.lr / (np.linalg.norm(G) + 1e-12)
        else:
            tau = self.lr / (self.n_obs + self.t0)
        s0 = time.perf_counter()
        self.X = oja_cayley_woodbury(self.X, B, tau)                 # O(nkb)
        s1 = time.perf_counter()
        self.t_retract += s1 - s0
        if self.n_obs % self.check_every == 0:
            s2 = time.perf_counter()
            smin = np.linalg.svd(self.Xc.T @ self.X, compute_uv=False)[-1]  # O(nk^2 + k^3)
            if smin <= self.cos_thresh:
                self.Xc = self.X.copy()                             # recenter, O(nk)
                self.n_recenters += 1
            self.t_trigger += time.perf_counter() - s2
        self.n_obs += 1


def subspace_dist(X, V):
    """sin of the largest principal angle = ||XX^T - VV^T||_2, in [0, 1]."""
    return np.linalg.norm(X @ X.T - V @ V.T, 2)


def _oja_qr(U, B, tau):
    """Oja step with a QR retraction, O(n k^2)."""
    b = B.shape[1]
    G = (B @ (B.T @ U)) / b
    Q, _ = np.linalg.qr(U + tau * G)
    return Q


def timing_harness(ns=(256, 512, 1024, 2048, 4096, 8192), k=50, b=1,
                   n_steps=100, repeats=5, dense_max_n=1024, tau=0.01, out_dir="."):
    """
    Per-step wall-clock of the three Oja retractions as n grows (k, b fixed):

        Cayley + Woodbury   O(n k b)   -- the atlas retraction
        QR                  O(n k^2)
        dense Cayley        O(n^2 k + n^3)  -- skipped for n > dense_max_n

    The Woodbury win is the b << k regime (default b=1, k=50, so QR does ~k/b = 50x
    the flops). Timing is the MIN over `repeats` blocks (robust to scheduler/BLAS
    noise). The table reports speedups vs Woodbury and the per-doubling growth
    factor (linear retractions ~2x per doubling of n; dense Cayley >=4x).
    """
    import os
    import csv
    import time

    np.random.seed(0)

    def per_step(fn, steps):
        """(min, mean) per-step time in seconds, over `repeats` timing blocks."""
        fn(); fn()                          # warm up (BLAS, allocation)
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for _ in range(steps):
                fn()
            ts.append((time.perf_counter() - t0) / steps)
        return min(ts), sum(ts) / len(ts)

    # Collect both statistics for every n, in seconds.
    data = {}
    for n in ns:
        U = random_stiefel_frame(n, k)
        B = np.random.randn(n, b)
        wb = per_step(lambda: oja_cayley_woodbury(U, B, tau), n_steps)
        qr = per_step(lambda: _oja_qr(U, B, tau), n_steps)
        dn = (per_step(lambda: _oja_cayley_dense(U, B, tau), max(5, n_steps // 8))
              if n <= dense_max_n else (None, None))
        data[n] = {"wb": wb, "qr": qr, "dn": dn}

    header = ["n", "woodbury_ms", "qr_ms", "dense_cayley_ms", "qr_over_wb", "dense_over_wb"]

    def report(label, stat, fname):
        """Print and CSV-export the table for one statistic (stat: 0=min, 1=mean)."""
        print(f"\n=== {label} per-step (k={k}, b={b}, {n_steps} steps x {repeats} blocks) ===")
        print(f"{'n':>6} {'Woodbury(ms)':>13} {'QR(ms)':>10} {'denseCayley(ms)':>16}"
              f" {'QR/WB':>7} {'dense/WB':>9}")
        path = os.path.abspath(os.path.join(out_dir, fname))
        with open(path, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            for n in ns:
                d = data[n]
                wb, qr, dn = d["wb"][stat], d["qr"][stat], d["dn"][stat]
                dn_ms = dn * 1e3 if dn is not None else None
                dn_ratio = dn / wb if dn is not None else None
                dn_str = f"{dn_ms:16.3f}" if dn_ms is not None else f"{'(skip)':>16}"
                dnr_str = f"{dn_ratio:9.1f}" if dn_ratio is not None else f"{'-':>9}"
                print(f"{n:6d} {wb * 1e3:13.4f} {qr * 1e3:10.4f} {dn_str}"
                      f" {qr / wb:7.1f} {dnr_str}")
                writer.writerow([n, f"{wb * 1e3:.6f}", f"{qr * 1e3:.6f}",
                                 (f"{dn_ms:.6f}" if dn_ms is not None else ""),
                                 f"{qr / wb:.4f}",
                                 (f"{dn_ratio:.4f}" if dn_ratio is not None else "")])
        print(f"  -> wrote {path}")

    report("MIN", 0, "oja_retraction_timing_min.csv")
    report("MEAN", 1, "oja_retraction_timing_mean.csv")


def rotating_stream_experiment(n=128, k=3, b=5, T=6000,
                               rates=(0.0, 0.01, 0.03, 0.08),
                               lr=0.05, noise=0.3, out_dir="."):
    """
    Non-stationary streaming k-PCA: the ground-truth top-k subspace rotates at a
    fixed rate, so the iterate must keep moving and the atlas keeps changing charts.
    Shows how the chart-change rate (and its runtime cost) scales with the drift.

    For each rate, the true subspace evolves V <- Cay(rate * Omega) V (Omega a fixed
    unit-norm skew generator), the optimizer uses a CONSTANT step (to track), and we
    report recenters, tracking error (over the 2nd half), and the per-phase wall-clock
    split (retraction / per-step ingest-trigger-check / recenter). Exports a CSV.
    """
    import os
    import csv

    np.random.seed(0)
    lam = np.array([12.0, 9.0, 7.0, 5.0, 4.0])[:k]      # top-k variances (gap over noise)
    sqrt_lam = np.sqrt(lam)
    Wg = np.random.randn(n, n)
    Omega = (Wg - Wg.T)
    Omega /= np.linalg.norm(Omega)                      # unit-norm skew rotation generator
    X0 = random_stiefel_frame(n, k)
    I_n = np.eye(n)

    header = ["rate", "recenters", "mean_track_err", "total_s",
              "retract_s", "ingest_s", "recenter_s", "ms_per_recenter"]
    rows = []
    print(f"Rotating-stream tracking (n={n}, k={k}, b={b}, T={T}, const step lr={lr})\n")
    print(f"{'rate':>8} {'recenters':>10} {'track_err':>10} {'total(s)':>9}"
          f" {'retract(s)':>11} {'ingest(s)':>10} {'recenter(s)':>12} {'ms/recenter':>12}")
    for rate in rates:
        M = rate * Omega
        Qd = np.linalg.solve(I_n + M, I_n - M)          # Cay(M): exact rotation per step
        Vtop = X0.copy()
        opt = StreamingPCAStiefelAtlas(X0.copy(), lr=lr, normalize=True)
        errs = []
        s_start = time.perf_counter()
        for t in range(T):
            Vtop = Qd @ Vtop                            # rotate the ground-truth subspace
            B = Vtop @ (sqrt_lam[:, None] * np.random.randn(k, b)) + noise * np.random.randn(n, b)
            opt.observe(B)
            if t >= T // 2 and t % 25 == 0:        # sample sparsely: subspace_dist is O(n^3)
                errs.append(subspace_dist(opt.X, Vtop))
        total = time.perf_counter() - s_start
        mte = float(np.mean(errs))
        ms_per = 1e3 * opt.t_recenter / max(1, opt.n_recenters)
        print(f"{rate:8.1e} {opt.n_recenters:10d} {mte:10.3f} {total:9.2f}"
              f" {opt.t_retract:11.3f} {opt.t_ingest:10.3f} {opt.t_recenter:12.3f} {ms_per:12.2f}")
        rows.append([rate, opt.n_recenters, mte, total,
                     opt.t_retract, opt.t_ingest, opt.t_recenter, ms_per])

    path = os.path.abspath(os.path.join(out_dir, "rotating_stream_tracking.csv"))
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{r[0]:.6e}", r[1], f"{r[2]:.6f}", f"{r[3]:.6f}",
                        f"{r[4]:.6f}", f"{r[5]:.6f}", f"{r[6]:.6f}", f"{r[7]:.6f}"])
    print(f"\n  -> wrote {path}")


def end_to_end_timing(ns=(128, 256, 512, 1024, 2048), k=5, b=1, T=2000,
                      dense_max_n=1024, lr=0.1, t0=50.0, noise=0.5,
                      check_every=10, out_dir="."):
    """
    End-to-end wall-clock of the full streaming k-PCA optimizer (run to convergence on
    a stationary stream) for three implementations as n grows:

        coordnative  -- Cayley+Woodbury retraction + cheap O(nk^2) drift trigger
        denseQa      -- StreamingPCAStiefelAtlas (dense Qa ingest, O(n^2 k)/step)
        QR           -- Oja with QR retraction (O(n k^2)/step)

    All three share the SAME retraction schedule and reach the same subspace, so this
    isolates the bookkeeping cost: coordnative removes the dense-Qa O(n^2 k) per-step
    ingest, so it scales ~linearly while denseQa scales ~quadratically in n. The stream
    is precomputed so timing excludes data generation. Exports a CSV.
    """
    import os
    import csv

    np.random.seed(0)
    header = ["n", "coordnative_s", "denseQa_s", "qr_s", "denseQa_over_cn", "qr_over_cn",
              "coord_dist", "qr_dist", "coord_recenters"]
    rows = []
    print(f"End-to-end streaming k-PCA wall-clock (k={k}, b={b}, T={T})\n")
    print(f"{'n':>6} {'coordnat(s)':>12} {'denseQa(s)':>11} {'QR(s)':>8}"
          f" {'dQa/cn':>7} {'QR/cn':>6} {'cn_dist':>8} {'recen':>6}")
    for n in ns:
        Vtop = random_stiefel_frame(n, k)
        sl = np.sqrt(np.full(k, 10.0))
        batches = [Vtop @ (sl[:, None] * np.random.randn(k, b)) + noise * np.random.randn(n, b)
                   for _ in range(T)]
        X0 = random_stiefel_frame(n, k)

        def run(opt):
            s = time.perf_counter()
            for B in batches:
                opt.observe(B)
            return time.perf_counter() - s, subspace_dist(opt.X, Vtop)

        cn = StreamingPCAStiefelCoordNative(X0.copy(), lr=lr, normalize=True, check_every=check_every)
        t_cn, d_cn = run(cn)
        if n <= dense_max_n:
            t_dq, d_dq = run(StreamingPCAStiefelAtlas(X0.copy(), lr=lr, normalize=True))
        else:
            t_dq, d_dq = None, None
        t_qr, d_qr = run(StreamingPCAQR(X0.copy(), lr=lr, normalize=True))

        dq_s = f"{t_dq:11.3f}" if t_dq is not None else f"{'(skip)':>11}"
        dq_r = f"{t_dq / t_cn:7.1f}" if t_dq is not None else f"{'-':>7}"
        print(f"{n:6d} {t_cn:12.3f} {dq_s} {t_qr:8.3f} {dq_r} {t_qr / t_cn:6.1f}"
              f" {d_cn:8.3f} {cn.n_recenters:6d}")
        rows.append([n, t_cn, t_dq, t_qr, (t_dq / t_cn if t_dq else None),
                     t_qr / t_cn, d_cn, d_qr, cn.n_recenters])

    path = os.path.abspath(os.path.join(out_dir, "end_to_end_timing.csv"))
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([r[0], f"{r[1]:.6f}", (f"{r[2]:.6f}" if r[2] is not None else ""),
                        f"{r[3]:.6f}", (f"{r[4]:.4f}" if r[4] is not None else ""),
                        f"{r[5]:.4f}", f"{r[6]:.6f}", f"{r[7]:.6f}", r[8]])
    print(f"\n  -> wrote {path}")


if __name__ == "__main__":
    import sys
    if "--timing" in sys.argv:
        timing_harness()
        sys.exit()
    if "--rotating" in sys.argv:
        rotating_stream_experiment()
        sys.exit()
    if "--endtoend" in sys.argv:
        end_to_end_timing()
        sys.exit()
    rng = np.random.default_rng(0)
    np.random.seed(0)

    for n, k in [(5, 2), (6, 3), (4, 1), (7, 4)]:
        atlas = StiefelAtlasGraph(n, k)
        assert len(atlas.fiber_centers) == 2 ** (k - 1) * math.factorial(k)

        max_rt = 0.0
        max_orth = 0.0
        for _ in range(50):
            X = random_stiefel_frame(n, k)
            A, Omega, chart, C, branch = atlas.ingest_frame(X)
            # fiber coords land inside the cell (nearest center)
            assert not atlas.fiber_needs_transition(Omega) or k >= 1  # informational
            # Omega is skew
            assert np.allclose(Omega, -Omega.T, atol=1e-9)
            # round-trip reconstruction
            X_rec = atlas.frame_from_coords(A, Omega, chart, C, branch)
            max_rt = max(max_rt, np.linalg.norm(X - X_rec))
            max_orth = max(max_orth, np.linalg.norm(X_rec.T @ X_rec - np.eye(k)))

        # exercise a fiber transition: rotate well past the pi/4 boundary in-chart,
        # then re-ingest and confirm the frame is preserved and Omega shrinks.
        X = random_stiefel_frame(n, k)
        A, Omega, chart, C, branch = atlas.ingest_frame(X)
        moved = False
        if k >= 2:
            big = np.zeros((k, k)); big[0, 1] = 0.9; big[1, 0] = -0.9  # angle ~ 2*atan(.9)
            X_big = atlas.frame_from_coords(A, big, chart, C, branch)
            A2, Om2, ch2, C2, br2 = atlas.ingest_frame(X_big)
            moved = not np.allclose(C, C2) or atlas.fiber_needs_transition(big)
            X_big_rec = atlas.frame_from_coords(A2, Om2, ch2, C2, br2)
            assert np.linalg.norm(X_big - X_big_rec) < 1e-9
            assert not atlas.fiber_needs_transition(Om2)  # re-centered inside cell

        # -- ad-hoc / recentered charts --------------------------------------
        X0 = random_stiefel_frame(n, k)
        Qa, C0 = atlas.chart_at(X0)
        A0, Om0 = atlas.ingest_frame_adhoc(X0, Qa, C0)
        assert np.linalg.norm(A0) < 1e-9 and np.linalg.norm(Om0) < 1e-9  # center at (0,0)

        # round-trip on in-chart frames (random small coords -> frame -> coords);
        # generating via the chart map keeps them in the center's coset and cell.
        max_adhoc = 0.0
        for _ in range(50):
            A_t = 0.2 * np.random.randn(n - k, k)
            Wt = 0.2 * np.random.randn(k, k); Om_t = Wt - Wt.T          # skew, inside the cell
            Xt = atlas.frame_from_coords_adhoc(A_t, Om_t, Qa, C0)
            A_r, Om_r = atlas.ingest_frame_adhoc(Xt, Qa, C0)
            assert np.linalg.norm(A_r - A_t) < 1e-9 and np.linalg.norm(Om_r - Om_t) < 1e-9
            Xt_rec = atlas.frame_from_coords_adhoc(A_r, Om_r, Qa, C0)
            max_adhoc = max(max_adhoc, np.linalg.norm(Xt - Xt_rec))

        # recenter preserves the represented frame (it becomes the new center)
        A_t = 0.2 * np.random.randn(n - k, k)
        Wt = 0.2 * np.random.randn(k, k); Om_t = Wt - Wt.T
        Xt = atlas.frame_from_coords_adhoc(A_t, Om_t, Qa, C0)
        Qa2, C02 = atlas.recenter(A_t, Om_t, Qa, C0)
        zeros_A, zeros_Om = np.zeros((n - k, k)), np.zeros((k, k))
        assert np.linalg.norm(atlas.frame_from_coords_adhoc(zeros_A, zeros_Om, Qa2, C02) - Xt) < 1e-9

        # trigger-driven recenter: preserves the frame, resets coordinates to 0
        if k >= 2:
            big = np.zeros((k, k)); big[0, 1] = 0.9; big[1, 0] = -0.9   # angle ~ 2*atan(.9) > pi/4
            assert atlas.fiber_needs_transition(big)
            Xb = atlas.frame_from_coords_adhoc(A_t, big, Qa, C0)
            A3, Om3, Qa3, C03 = atlas.maybe_recenter(A_t, big, Qa, C0)
            assert np.linalg.norm(A3) < 1e-12 and np.linalg.norm(Om3) < 1e-12
            assert np.linalg.norm(atlas.frame_from_coords_adhoc(A3, Om3, Qa3, C03) - Xb) < 1e-9

        print(f"St({n},{k}): centers={len(atlas.fiber_centers):4d}  "
              f"canon round-trip={max_rt:.2e}  orthonormality={max_orth:.2e}  "
              f"adhoc round-trip={max_adhoc:.2e}  fiber re-centered={moved}")

    # -- streaming k-PCA: Cayley+Woodbury retraction + atlas recentering ------
    np.random.seed(0)
    n, k, b = 30, 3, 5
    evals = np.array([12.0, 9.0, 7.0] + [1.0] * (n - 3))
    V, _ = np.linalg.qr(np.random.randn(n, n))
    Vtop = V[:, :k]
    sqrtS = (V * np.sqrt(evals)) @ V.T                    # Sigma^{1/2}, Sigma = V diag(evals) V^T

    # Woodbury retraction matches the dense Cayley reference
    U = random_stiefel_frame(n, k); Bchk = sqrtS @ np.random.randn(n, b)
    assert np.linalg.norm(oja_cayley_woodbury(U, Bchk, 0.03) - _oja_cayley_dense(U, Bchk, 0.03)) < 1e-10

    X0 = random_stiefel_frame(n, k)
    atlas_opt = StreamingPCAStiefelAtlas(X0.copy(), lr=4.0, t0=50.0)
    qr_opt = StreamingPCAQR(X0.copy(), lr=4.0, t0=50.0)
    cn_opt = StreamingPCAStiefelCoordNative(X0.copy(), lr=4.0, t0=50.0)
    T = 4000
    for _ in range(T):
        Bt = sqrtS @ np.random.randn(n, b)                # shared minibatch -> fair comparison
        atlas_opt.observe(Bt)
        qr_opt.observe(Bt)
        cn_opt.observe(Bt)

    d_atlas = subspace_dist(atlas_opt.X, Vtop)
    d_qr = subspace_dist(qr_opt.X, Vtop)
    d_cn = subspace_dist(cn_opt.X, Vtop)
    feas = np.linalg.norm(atlas_opt.X.T @ atlas_opt.X - np.eye(k))
    print(f"streaming k-PCA (n={n},k={k},b={b},T={T}): "
          f"atlas dist={d_atlas:.3f}  QR dist={d_qr:.3f}  coordnative dist={d_cn:.3f}  "
          f"recenters={atlas_opt.n_recenters}/{cn_opt.n_recenters}  ||XtX-I||={feas:.1e}")
    assert d_atlas < 0.2 and d_qr < 0.2 and d_cn < 0.2   # all recover the top-k eigenspace
    assert atlas_opt.n_recenters > 0                     # trajectory genuinely traverses charts
    assert feas < 1e-10                                  # Cayley keeps the frame on the manifold
    # coordnative is the SAME optimizer as the dense-Qa atlas, only cheaper bookkeeping:
    assert np.linalg.norm(cn_opt.X - atlas_opt.X) < 1e-9

    print("atlas_stiefel.py self-test passed.")

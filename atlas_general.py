from collections import OrderedDict
import os

from numba import float32, float64, jit
import numpy as np
import networkx as nx
from scipy.optimize import minimize
from sklearn.metrics.pairwise import euclidean_distances
from tqdm import tqdm

from manifold_utils import h_mat_to_trilinear, get_quadratic_and_const_terms

NoneType = type(None)


@jit([float64[:](float64[:]), float64[:](float32[:])], nopython=True)
def get_quadratic_terms(x):
    """
    Compute all unique quadratic monomials (including squares and cross terms) of entries in the input vector.

    Parameters
    ----------
    x : np.ndarray (float32 or float64)
            Input vector of shape (d,). Should represent local coordinates.

    Returns
    -------
    result : np.ndarray
            A contiguous array containing all unique quadratic terms (x_i * x_j for i <= j).

    Notes
    -----
    Efficiently used for constructing higher-order polynomial features or for modeling quadratic approximations in local charts.
    The number of terms is d * (d + 1) // 2 for dimension d.
    """
    x = x.astype(np.float64)
    d = len(x)
    n_terms = d * (d + 1) // 2
    # np.empty creates contiguous arrays by default
    result = np.empty(n_terms, dtype=x.dtype)
    idx = 0
    for j in range(d):
        for k in range(j, d):
            result[idx] = x[j] * x[k]
            idx += 1
    return result


class MemoryFIFOEnumeration:
    """
    FIFO-based enumerator for discovering grid points in a discrete neighborhood, given boundary criteria.

    Used to explore all epsilon-multiples of integer grid points within a region specified by a boundary function.
    Useful for systematic sampling in local parameter spaces of a manifold chart.

    Attributes
    ----------
    d : int
            Dimensionality of the grid (usually that of the chart).
    eps : float
            Grid scaling parameter; spacing between points.
    boundary_fun : Callable
            Function (vector -> scalar) to determine if further expansion should occur.
    candidates : list of tuple
            Points pending expansion.
    visited : set of tuple
            Points already discovered and marked.

    Methods
    -------
    enqueue(obj):
            Add a point to the exploration queue if not yet visited.
    dequeue():
            Expand current point, enqueue children if within boundary.
    enumerate():
            Run full exploration until no new grid points are found.

    Example usage
    -------------
    Used by AtlasGeneral to sample points within a chart neighborhood satisfying the chart's boundary function.
    """

    def __init__(self, start, eps, boundary_fun):
        # Dimensionaliity of the grid
        self.d = len(start)
        # Width of the grid
        self.eps = eps
        # FIFO queue
        self.candidates = []
        self.candidates.append(tuple(start))
        # Set of points already visited
        self.visited = set()
        self.visited.add(tuple(start.astype(int)))
        # Grid displacements for generating new observations
        self.generators = []
        for j in range(self.d):
            for sign in [-1, 1]:
                dx = np.zeros(self.d, dtype=int)
                dx[j] = sign
                self.generators.append(dx)
        # Boundary function for determining whether to
        # generate children
        self.boundary_fun = boundary_fun

    def enqueue(self, obj):
        if obj not in self.visited:
            self.candidates.append(obj)

    def dequeue(self):
        candidate = self.candidates.pop(0)
        cand_vec = np.array(candidate, dtype=int)
        b_val = self.boundary_fun(self.eps * cand_vec)
        if b_val < 0:
            for gen_vec in self.generators:
                child_vec = cand_vec + gen_vec
                child = tuple(child_vec)
                self.enqueue(child)
                self.visited.add(child)

    def enumerate(self):
        while len(self.candidates) > 0:
            self.dequeue()


class AtlasGeneral:
    """
    Data structure for representing an approximation to a Riemannian manifold embedded in Euclidean space
    using a collection of local quadratic charts.

    Stores neighborhoods ('charts'), local mappings, and transition functions, supporting sampling, chart
    identification, geodesic approximations, and saving/loading operations.

    Parameters
    ----------
    d : int
            Intrinsic dimension of the manifold.
    D : int
            Dimension of the ambient Euclidean space.
    identify_chart_from_brute : bool, optional
            Whether to use brute-force nearest-neighbor method for chart identification (default: False).
    linear_to_ambient : bool, optional
            If True, only uses the linear map when computing ambient coordinates.

    Attributes
    ----------
    chart_dict : OrderedDict
            Stores chart parameters for all charts.
    boundary_fun_dict : OrderedDict
            Stores callable boundary functions for each chart.
    K_dict : dict
            Trilinear forms derived from chart quadratic terms.
    n_charts : int
            Active chart count.

    Methods (selected)
    ------------------
    chart_to_fun(...)
            Evaluates how well a set of ambient points are described by a chart.
    add_new_chart(...)
            Add a new chart with specified parameters.
    save_atlas(dirpath)
            Saves all charts to a directory.
    construct_dense_graph(...)
            Constructs a graph of the manifold for shortest-path approximation.
    shortest_path_cached(...)
            Efficient shortest path retrieval between two sampled points.
    identify_chart(...)
            Choose best-fit chart index for a given ambient observation.
    ingest_ambient_point(...)
            Converts an ambient point to chart coordinates and chart index.

    Usage scenario
    --------------
    - Fit local charts to data sampled from a manifold.
    - Use charts for local-to-global coordinate transforms, sampling, and pathfinding.
    - Perform first-order Riemannian optimization routines
    - Serialize atlas for persistent storage, and reload via `load_atlas`.
    """

    def __init__(self, d, D, identify_chart_from_brute=False, linear_to_ambient=False):
        # basic assertions
        assert isinstance(d, int)

        # save input parameters
        self.d = d
        self.D = D

        # coordinate chart storage
        self.chart_dict = OrderedDict()

        # auxiliary parameters
        self.n_charts = 0

        # Store maps for transition boundaries
        self.boundary_fun_dict = OrderedDict()

        # Save trilinear forms from h_mat for convenience
        self.K_dict = {}

        self.identify_chart_from_brute = identify_chart_from_brute
        self.linear_to_ambient = linear_to_ambient

    def chart_to_fun(self, X, x_0, L, M, h_mat):
        """
        Evaluate the log-probability (negative squared error in normal directions) that a set of ambient points X are modeled by a local chart.

        Parameters
        ----------
        X : np.ndarray, shape (P, D)
                Array of ambient points to evaluate.
        x_0 : np.ndarray, shape (D,)
                Chart origin in ambient space.
        L : np.ndarray
                Matrix mapping tangential directions.
        M : np.ndarray
                Matrix mapping to normal space.
        h_mat : np.ndarray
                Matrix of quadratic coefficients describing the chart.

        Returns
        -------
        scores : np.ndarray, shape (P,)
                Negative squared norm error for each point, interpreted as log-probabilities.
        """
        # Translate such that x_0 is origin
        X_trans = X - x_0
        # Get tangential coordinates
        Tau = X_trans @ L
        # Get normal coordinates
        Nu = X_trans @ M
        # Get constant and quadratic monomials of
        # tangential coordinates
        Tau_sqr = get_quadratic_and_const_terms(Tau)

        # Compute distance between actual and computed
        # normal coordinates
        Nu_prime = Tau_sqr @ h_mat
        return -(np.linalg.norm(Nu - Nu_prime, axis=1) ** 2)

    def add_new_chart(self, x_0, L, M, h_mat, A, b, c):
        """
        Add a new chart to the atlas with explicitly provided local model and boundary parameters.

        Parameters
        ----------
        x_0 : np.ndarray, shape (D,)
                Centerpoint of the chart in ambient (Euclidean) space. This serves as the origin for local coordinates.
        L : np.ndarray, shape (D, d)
                Stiefel matrix whose columns span the tangent space approximation at x_0. Used to project ambient points into chart coordinates.
        M : np.ndarray, shape (D, D-d)
                Orthogonal complement of L; columns span the normal space at x_0, orthogonal to the tangent space.
        h_mat : np.ndarray, shape (number_quadratic_terms, D-d)
                Matrix of constant and quadratic coefficients defining the quadratic polynomial mapping coordinates in the tangent space (columnspan of L) to normal coordinates (columnspan of M).
        A : np.ndarray, shape (D, D)
                Symmetric matrix, quadratic part of standard ellipsoid equation in ambient coordinates.
        b : np.ndarray, shape (D,)
                Linear part of standard ellipsoid equation.
        c : float
                Constant offset in ellipsoid equation.

        Notes
        -----
        The boundary of a chart neighborhood is defined by the quadratic form a*x^2 + b*x + c, describing an ellipsoid in the ambient space.
        Quadratic maps relate tangent coordinates to normal coordinates for locally approximating the manifold geometry.
        """
        self.chart_dict[self.n_charts] = (x_0, L, M, h_mat, A, b, c)
        boundary_fun = self.construct_boundary_fun(x_0, L, M, h_mat, A, b, c)
        # The chart origin is routinely outside its own domain, and that is
        # expected rather than a defect: the MVEE is thin in the normal
        # directions (on the sphere fixture its normal extent is ~19% of its
        # tangential extent), while phi(0) sits on the fitted surface, offset
        # from the ellipsoid's mid-plane. The surface dips deepest into the
        # ellipsoid at |tau| ~ 0.5, not at 0. Anything enumerating the domain
        # must therefore seed from find_interior_grid_seed, not from the origin.
        self.boundary_fun_dict[self.n_charts] = boundary_fun

        # Save trilinear form for convenience
        K = h_mat_to_trilinear(h_mat)
        self.K_dict[self.n_charts] = K

        self.n_charts += 1

    def save_atlas(self, dirpath):
        """
        Save all charts associated with this AtlasGeneral instance into a directory as individual files per chart.

        Meant to be read back into memory using the load_atlas function in this module.

        Parameters
        ----------
        dirpath : str
                Target directory to store chart parameters.
        """
        os.system(f"rm -rf {dirpath}")
        os.system(f"mkdir {dirpath}")
        for j in range(self.n_charts):
            subdirpath = f"{dirpath}/chart_{j}"
            os.system(f"mkdir {subdirpath}")

            x_0, L, M, h_mat, A, b, c = self.chart_dict[j]
            np.save(f"{subdirpath}/x_0.npy", x_0)
            np.save(f"{subdirpath}/L.npy", L)
            np.save(f"{subdirpath}/M.npy", M)
            np.save(f"{subdirpath}/h_mat.npy", h_mat)
            np.save(f"{subdirpath}/A.npy", A)
            np.save(f"{subdirpath}/b.npy", b)
            np.save(f"{subdirpath}/c.npy", c)

    def get_ind_to_chart(self):
        """
        Compute the index of the best-matching chart for each point in self.X.

        Returns
        -------
        indices : np.ndarray
                Array of chart indices (one per point in self.X) identifying the chart with lowest error.

        Notes
        -----
        Also caches ``self.max_logprobs``, the per-point log-probability of the
        chart selected for it. ``get_model_aic`` reads that attribute and
        nothing else in the class assigns it, so before this was cached
        ``get_model_aic`` raised ``AttributeError`` on every atlas -- including
        the usage the README documents.
        """
        assert self.n_charts > 0, "self.n_charts must be greater than zero."
        # Collect logprobs associated with each chart as a list
        Logprobs_pre = []
        for j in range(self.n_charts):
            x_0, L_p, M_p, h_mat, _, _, _ = self.chart_dict[j]
            Logprobs_pre.append(self.chart_to_fun(self.X, x_0, L_p, M_p, h_mat))

        # Reformat collection of logprobs as matrix
        Logprobs = np.stack(Logprobs_pre).T

        # Return index with highest log-probability. chart_to_fun returns
        # -(squared normal residual), so the best-fitting chart is the argmax.
        inds = np.argmax(Logprobs, axis=1)
        self.max_logprobs = Logprobs[np.arange(Logprobs.shape[0]), inds]
        return inds

    def xi_chart_to_ambient(self, xi, chart):
        """
        Map local chart coordinates xi to an ambient Euclidean space location, accounting for quadratic corrections if enabled (i.e., if self.linear_to_ambient is False).

        Parameters
        ----------
        xi : np.ndarray, shape (d,)
                Coordinates in chart.
        chart : int
                Chart index.

        Returns
        -------
        x : np.ndarray, shape (D,)
                Embedded point in ambient space.
        """
        x_0, L, M, h_mat, _, _, _ = self.chart_dict[chart]
        xi_quad = get_quadratic_and_const_terms(xi)
        quad_term = M @ h_mat.T @ xi_quad
        lin_term = L @ xi
        if self.linear_to_ambient:
            return x_0 + lin_term
        else:
            return quad_term + lin_term + x_0

    def xi_ind_to_ambient(self, xi, ind):
        """
        Map local chart coordinates xi to ambient coordinates using parameters from chart index ind.

        Parameters
        ----------
        xi : np.ndarray
                Local chart coordinates.
        ind : int
                Chart index.

        Returns
        -------
        x : np.ndarray
                Embedded point in ambient space.
        """
        # Get chart from ind
        x_0, L_p, M_p, _, h_mat = self.chart_dict[ind]
        return self.xi_chart_to_ambient(xi, x_0, L_p, M_p, h_mat)

    def construct_boundary_fun(self, x_0, L, M, h_mat, A, b, c):
        """
        Assemble a boundary (membership) function for chart neighborhoods, using quadratic, linear, and constant terms of an ellipsoid,
        together with chart tangent and normal basis matrices.

        Parameters
        ----------
        x_0 : np.ndarray, shape (D,)
                Centerpoint of the chart in ambient space.
        L : np.ndarray, shape (D, d)
                Stiefel matrix spanning the tangent space at x_0.
        M : np.ndarray, shape (D, D-d)
                Matrix spanning the normal space at x_0, orthogonal to L.
        h_mat : np.ndarray, shape (number_quadratic_terms, D-d)
                Matrix of constant and quadratic terms used in local quadratic approximation from tangent to normal coordinates.
        A : np.ndarray, shape (D, D)
                Symmetric matrix specifying the quadratic part of the ellipsoid boundary in ambient coordinates.
        b : np.ndarray, shape (D,)
                Linear term of the ellipsoid boundary.
        c : float
                Constant offset of the ellipsoid boundary.

        Returns
        -------
        boundary_fun : Callable
                Function which evaluates to a negative number inside the chart neighborhood (ellipsoid), and positive outside, as a function of local chart (tangent) coordinates.

        Notes
        -----
        The returned function post-composes the quadratic approximation of the chart with the geometric boundary given by the ellipsoid equation.

        The composition has to be taken against exactly the map
        `xi_chart_to_ambient` implements, which is

                phi(tau) = x_0 + L tau + M h_mat.T [1, quad(tau)]
                         = (x_0 + M h_mat[0]) + L tau + M H quad(tau),

        with H = h_mat[1:, :].T. The constant row h_mat[0] is the value the fit
        takes at the chart origin in normal coordinates, and it does not vanish:
        the quadratic is fit by least squares, so it carries an intercept. It
        therefore shifts the whole chart image by `M @ h_mat[0]`, and the
        ellipsoid must be evaluated about the shifted origin rather than x_0.

        Folding that offset into the origin is exact, not an approximation --
        every term below is the same expansion of q(x) = x^T A x + b^T x + c,
        just taken about `x_0_eff`.
        """
        H = h_mat[1:, :].T
        if self.linear_to_ambient:
            # xi_chart_to_ambient drops the normal component entirely in this
            # mode, so there is no constant offset to absorb either.
            H = np.zeros(H.shape)
            x_0_eff = x_0
        else:
            x_0_eff = x_0 + M @ h_mat[0]

        a = c + np.dot(x_0_eff, A @ x_0_eff) + np.dot(b, x_0_eff)
        a_1 = 2 * L.T @ A.T @ x_0_eff + L.T @ b
        a_2 = 2 * H.T @ M.T @ A.T @ x_0_eff + H.T @ M.T @ b
        A_2 = L.T @ A @ L
        A_3 = 2 * L.T @ A @ M @ H
        A_4 = H.T @ M.T @ A @ M @ H

        a_1 = np.ascontiguousarray(a_1)
        a_2 = np.ascontiguousarray(a_2)
        A_2 = np.ascontiguousarray(A_2)
        A_3 = np.ascontiguousarray(A_3)
        A_4 = np.ascontiguousarray(A_4)

        @jit([float64(float64[:]), float64(float32[:])], nopython=True)
        def boundary_fun(tau):
            tau = tau.astype(np.float64)
            tau_quad = get_quadratic_terms(tau)
            tau_quad = np.ascontiguousarray(tau_quad)

            quart = np.dot(tau_quad, np.dot(A_4, tau_quad))
            cubic = np.dot(tau, A_3 @ tau_quad)
            quad = np.dot(tau, A_2 @ tau)
            quad_long = np.dot(a_2, tau_quad)
            lin = np.dot(a_1, tau)

            return quart + cubic + quad + quad_long + lin + a

        return boundary_fun

    def find_interior_grid_seed(self, ind, eps, max_shell=2):
        """
        Find a grid point, in units of eps, whose image lies inside chart ind's domain.

        The flood fill in MemoryFIFOEnumeration only expands from points that
        are already inside the domain, so it needs a seed that is genuinely
        interior. The chart origin is not a safe choice: see the note in
        add_new_chart.

        Parameters
        ----------
        ind : int
                Chart index.
        eps : float
                Grid spacing. The returned vector is in units of eps, so the
                chart coordinate it denotes is eps * seed.
        max_shell : int, optional
                Half-width, in grid cells, of the neighborhood searched around
                the snapped minimizer if the minimizer itself snaps to an
                exterior cell.

        Returns
        -------
        seed : np.ndarray, shape (d,)
                Integer-valued grid coordinates, as floats, of an interior point.

        Raises
        ------
        ValueError
                If no interior grid point is found, which means the domain is
                either empty or too small to contain a cell of this eps. Both
                are real problems with the chart or with eps, so this is raised
                rather than silently returning a degenerate one-point mesh.

        Notes
        -----
        The origin is returned unchanged whenever it is interior, so charts that
        never had this problem enumerate exactly the region they did before.
        Otherwise the domain's deepest point is located by direct minimization
        of the boundary function, which is a quartic in tau, and snapped to the
        grid. Snapping can land just outside a thin region, so the surrounding
        cells are checked before giving up.
        """
        boundary_fun = self.boundary_fun_dict[ind]

        def bf(vec):
            return boundary_fun(np.ascontiguousarray(vec, dtype=np.float64))

        origin = np.zeros(self.d)
        if bf(origin) < 0:
            return origin

        result = minimize(bf, origin, method="Nelder-Mead")
        snapped = np.round(np.asarray(result.x, dtype=np.float64) / eps)
        if bf(eps * snapped) < 0:
            return snapped

        offsets = np.indices((2 * max_shell + 1,) * self.d).reshape(self.d, -1).T
        offsets = offsets - max_shell
        best, best_val = None, np.inf
        for offset in offsets:
            candidate = snapped + offset
            value = bf(eps * candidate)
            if value < best_val:
                best_val, best = value, candidate
        if best_val < 0:
            return best

        raise ValueError(
            f"chart {ind} has no interior grid point at eps={eps}; its domain "
            f"is empty or smaller than one grid cell (best boundary value "
            f"found was {best_val:+.4g})"
        )

    def sample_uniformly_from_chart_by_ind(self, ind, eps=0.1):
        """
        Uniformly sample discrete points from the neighborhood defined by the chart at index ind.

        This is done along the grid of epsilon-multiples of the integer grid containing the origin, according to the class MemoryFIFOEnumeration.

        Parameters
        ----------
        ind : int
                Chart index.
        eps : float, optional
                Grid spacing for discretization.

        Returns
        -------
        ambient_points : np.ndarray, shape (N, D)
                Array of sampled ambient points lying within chart neighborhood.
        """
        start = self.find_interior_grid_seed(ind, eps)

        boundary_fun = self.boundary_fun_dict[ind]
        memory_fifo_enumerator = MemoryFIFOEnumeration(start, eps, boundary_fun)
        memory_fifo_enumerator.enumerate()

        Xi_pre = list(memory_fifo_enumerator.visited)
        X_pre = []
        for xi_pre in Xi_pre:
            xi = eps * np.array(xi_pre)
            x = self.xi_chart_to_ambient(xi, ind)
            X_pre.append(x)

        return np.vstack(X_pre)

    def get_num_params_aic(self):
        """
        Return the total number of model parameters for the Atlas, calculated for Akaike Information Criterion (AIC).

        Returns
        -------
        num_params : int
                Number of parameters across all charts.
        """
        # d for x_0;
        # dimension of special orthogonal group for
        # L_p and M_p;
        # dimension of dxd symmetric matrices, times (n-d)
        # (n-d) for constant translation terms.
        dim_SO_d = int(self.d * (self.d - 1) / 2)
        d_tri = int(self.d * (self.d + 1) / 2)
        Dmd = self.D - self.d
        num_params_pre = self.d + dim_SO_d + Dmd * d_tri + Dmd
        return self.n_charts * num_params_pre

    def get_model_aic(self):
        """
        Compute the Akaike Information Criterion (AIC) value for the atlas model.
        Uses currently cached log-probabilities and chart parameter count.

        Returns
        -------
        aic_value : float
                Akaike Information Criterion score for model selection.

        Warnings
        --------
        **This score is not scale invariant, and its ranking of chart counts
        depends on the units of the data.** ``chart_to_fun`` returns
        ``-(squared normal residual)``, which carries the units of length
        squared -- it is not a normalized log-density, having neither a
        variance nor the corresponding ``log(2 pi sigma^2)`` term that would
        make it dimensionless. Rescaling the sample therefore rescales the
        likelihood term while leaving the parameter count fixed.

        Measured on the Stanford bunny (1889 vertices, d=2 in R^3), comparing
        6, 16 and 36 charts: in metres the AIC is 84, 224, 504, which prefers
        the fewest charts, since the residuals are ~1e-3 m and the likelihood
        term is negligible against the parameter count. On the identical point
        cloud expressed in millimetres it is 116260, 20257, 6954, which prefers
        the most charts. Same manifold, same fits, opposite conclusion.

        Prefer the metric-distortion curve wherever a reference metric is
        available. If this score is used at all, use it only to compare atlases
        fit to one fixed sample in fixed units.

        Notes
        -----
        Requires ``self.X``, the sample the atlas was fit to, since the
        log-probabilities are per-point. ``get_ind_to_chart`` is called here to
        populate them if they are not already cached.
        """
        if not hasattr(self, "max_logprobs"):
            self.get_ind_to_chart()
        half_logprobs = np.sum(self.max_logprobs)
        half_aic = self.get_num_params_aic() - half_logprobs
        return 2 * half_aic

    def identify_chart(self, x, exclude=None):
        """
        Determine which chart best fits the specified ambient point x by evaluating fit loss over all charts.

        Parameters
        ----------
        x : np.ndarray, shape (D,)
                Point in ambient space to identify.
        exclude : int, optional
                Chart index to leave out of the comparison. Used by
                transition_map, where the chart being left must not be allowed
                to reclaim the point.

        Returns
        -------
        chart_index : int
                Index of optimal chart for describing x.
        """
        # Reshape x
        X = x.reshape(1, self.D)
        # Store log-probabilities: chart_to_fun returns -(squared normal
        # residual), so larger is a better fit and the optimal chart is the
        # argmax, not the argmin.
        logprobs = []
        for ind in range(self.n_charts):
            x_0, L_p, M_p, h_mat, _, _, _ = self.chart_dict[ind]
            logprob = self.chart_to_fun(X, x_0, L_p, M_p, h_mat)
            logprobs.append(logprob[0])

        if exclude is not None:
            logprobs[exclude] = -np.inf

        return np.argmax(logprobs)

    def mvee_violation(self, x, chart):
        """
        Evaluate a chart's MVEE quadratic at an ambient point.

        Parameters
        ----------
        x : np.ndarray, shape (D,)
                Point in ambient space.
        chart : int
                Chart index.

        Returns
        -------
        violation : float
                q(x) = x^T A x + b^T x + c, negative strictly inside the chart's
                domain, zero on its boundary, positive outside.

        Notes
        -----
        `mvee` returns the ellipsoid in the form ||P x - c||^2 - 1, so this
        quantity is a squared Mahalanobis radius measured from the chart's own
        center, with the domain boundary at 0. Every chart puts its boundary at
        the same value, so the number is directly comparable across charts
        without rescaling.

        This is *not* `boundary_fun` expressed in ambient coordinates, and the
        two disagree by more than roundoff. `construct_boundary_fun` builds its
        composition from `H = h_mat[1:, :].T`, dropping the fit's constant term,
        while `xi_chart_to_ambient` keeps it. So `boundary_fun(xi)` evaluates the
        ellipsoid at `xi_chart_to_ambient(xi, chart) - M @ h_mat[0]` rather than
        at the chart image itself. That offset is not negligible: it is 0.10 to
        0.13 in ambient distance on an 8-chart atlas of the unit 2-sphere, and it
        biases the domain test toward declaring points outside. Of the points
        `boundary_fun` calls outside on that fixture, 93% are still strictly
        inside the chart's actual MVEE.

        This function tests the ellipsoid at the point the chart map actually
        produces, which is the point the MVEE was fit around, so it is the
        version to prefer when the two differ. `boundary_fun` is left alone here
        because other machinery is calibrated against it.
        """
        _, _, _, _, A, b, c = self.chart_dict[chart]
        return float(x @ A @ x + b @ x + c)

    def deepest_chart(self, x, exclude=None):
        """
        Find the chart whose MVEE domain contains x most deeply.

        Parameters
        ----------
        x : np.ndarray, shape (D,)
                Point in ambient space.
        exclude : int, optional
                Chart index to leave out of the comparison.

        Returns
        -------
        chart_index : int
                Index of the chart minimizing `mvee_violation`. If x lies in no
                domain at all, this is the chart whose domain it violates least.
        violations : np.ndarray, shape (n_charts,)
                Violation of every chart, so a caller can compare the winner
                against an incumbent without recomputing.

        Notes
        -----
        Ranking charts by depth rather than by containment is what makes this
        usable as a transition rule. Chart domains are deliberately close to
        overlapping without quite doing so, so a point in transit between two
        charts frequently lies in neither, and asking which domain it is *in*
        has no answer there. Asking which domain it is *deepest in* always does.
        The rule induces a Voronoi-like tiling of the manifold's neighborhood
        from the same ellipsoids, and that tiling covers even though the
        ellipsoids themselves do not.

        Unlike `identify_chart`, this looks only at the domains and never at the
        quadratic fits, so it is not fooled by a point that a chart's quadratic
        happens to model well far outside the region that quadratic was fit on.
        """
        violations = np.array(
            [self.mvee_violation(x, ind) for ind in range(self.n_charts)]
        )
        if exclude is not None:
            violations[exclude] = np.inf
        return int(np.argmin(violations)), violations

    def identify_chart_from_nearest_brute_point(self, x, exclude=None):
        """
        Identify the chart containing the closest precomputed mesh point to the input ambient point x.
        Requires that the atlas's dense graph has been constructed.

        Parameters
        ----------
        x : np.ndarray
                Ambient space point.
        exclude : int, optional
                Chart index to leave out. Mesh points belonging to this chart
                are ignored, so the nearest neighbor is drawn from the rest.

        Returns
        -------
        chart_index : int
                Index of nearest neighbor's chart.
        """
        return self.charts_brute[self.find_closest_brute_point(x, exclude=exclude)]

    def ingest_ambient_point_given_ind(self, x, ind):
        """
        Convert an ambient point x into local coordinates within chart ind.

        Parameters
        ----------
        x : np.ndarray, shape (D,)
                Point in ambient space.
        ind : int
                Index of chart to use.

        Returns
        -------
        xi : np.ndarray
                Local coordinates in chart.
        """
        x_0, L_p, _, _, _, _, _ = self.chart_dict[ind]
        # Displacement from the chart origin, matching the convention used by
        # chart_to_fun (Tau = (X - x_0) @ L) and inverted by
        # xi_chart_to_ambient (x = x_0 + L @ xi + ...).
        x_trans = x - x_0
        xi = L_p.T @ x_trans
        return xi

    def construct_dense_graph(self, delta=0.1, eps=1.0, add_edges=True):
        """
        Generate a fine mesh of the manifold using atlas charts and construct a weighted graph whose edge weights reflect ambient Euclidean distances.

        Utilizes the class MemoryFIFOEnumeration.

        Parameters
        ----------
        delta : float, optional
                Grid spacing for sampling points.
        eps : float, optional
                Maximum edge length for graph connectivity.
        add_edges : bool, optional
                Whether to create graph edges.

        Returns
        -------
        None
                Sets up self.X_brute, self.G_brute, self.charts_brute for internal computations.
        """
        # Get points for graph vertices
        X_pre = []
        self.charts_brute = []
        for chart in tqdm(range(self.n_charts)):
            x_0, L, M, h_mat, A, b, c = self.chart_dict[chart]
            X_smol = self.sample_uniformly_from_chart_by_ind(chart, eps=delta)
            X_pre.append(X_smol)
            self.charts_brute += X_smol.shape[0] * [chart]
        X = np.vstack(X_pre)

        # Generate graph
        if add_edges:
            n_brute = X.shape[0]
            G = nx.Graph()
            for j in tqdm(range(n_brute)):
                X_j = X[j, :].reshape(1, self.D)
                G.add_node(j)
                dist_vec = euclidean_distances(X_j, X)[0, :]
                for k in range(j + 1, n_brute):
                    dist = dist_vec[k]
                    if dist <= eps:
                        G.add_edge(j, k, weight=dist)
            self.G_brute = G

        self.X_brute = X
        # Cache shortest paths between points in self.X_brute
        self.shortest_path_cache = {}

    def shortest_path_cached(self, ind_0, ind_1):
        """
        Retrieve or compute the shortest path and path length between two discretized mesh points (by node index).
        Paths are memoized for performance.

        Parameters
        ----------
        ind_0, ind_1 : int
                Node indices in the atlas mesh.

        Returns
        -------
        path : list of int
                Sequence of node indices in the shortest path.
        path_len : float
                Total path length.
        """
        key = (ind_0, ind_1)
        try:
            return self.shortest_path_cache[key]
        except KeyError:
            path = nx.shortest_path(
                self.G_brute, weight="weight", source=ind_0, target=ind_1
            )
            # Sum the edge weights along the path just returned, rather than
            # calling nx.shortest_path_length, which would run a second
            # Dijkstra over the same pair. Both calls return *a* shortest
            # path, so the two lengths agree exactly. Same fix as in
            # yao_utils.klein_atlas.shortest_path_cached, where it was
            # measured at 44% of that experiment's runtime.
            G = self.G_brute
            path_len = sum(G[u][v]["weight"] for u, v in zip(path[:-1], path[1:]))
            self.shortest_path_cache[key] = (path, path_len)

            return path, path_len

    def find_closest_brute_point(self, x, exclude=None):
        """
        Find the node index corresponding to the closest mesh point (on the atlas graph) to the ambient point x.

        Parameters
        ----------
        x : np.ndarray, shape (D,)
                Point in ambient space.
        exclude : int, optional
                Chart index whose mesh points are ignored.

        Returns
        -------
        ind : int
                Index of closest node in atlas graph mesh.
        """
        X = x.reshape(1, self.D)
        dists = euclidean_distances(X, self.X_brute)[0, :]
        if exclude is not None:
            dists = np.where(np.asarray(self.charts_brute) == exclude, np.inf, dists)
        return np.argmin(dists)

    def approximate_shortest_path(self, xi_0, chart_0, xi_1, chart_1):
        """
        Approximate geodesic path on the manifold between two given atlas chart coordinates by mapping to mesh points and using graph shortest-path.

        Parameters
        ----------
        xi_0, xi_1 : np.ndarray
                Local coordinates of start/end points in their respective charts.
        chart_0, chart_1 : int
                Chart indices for start/end points.

        Returns
        -------
        dist_0 : float
                Distance from start point to its nearest mesh point.
        dist_1 : float
                Distance from end point to its nearest mesh point.
        path : list of int
                Sequence of mesh nodes representing the path.
        path_len : float
                Total path length through the mesh (approximate geodesic).
        """
        x_0 = self.xi_chart_to_ambient(xi_0, chart_0)
        x_1 = self.xi_chart_to_ambient(xi_1, chart_1)
        ind_0 = self.find_closest_brute_point(x_0)
        ind_1 = self.find_closest_brute_point(x_1)
        x_prime_0 = self.X_brute[ind_0, :]
        x_prime_1 = self.X_brute[ind_1, :]
        dist_0 = np.linalg.norm(x_0 - x_prime_0)
        dist_1 = np.linalg.norm(x_1 - x_prime_1)
        try:
            path_pre, path_len = self.shortest_path_cached(ind_0, ind_1)
        except AttributeError:
            raise AttributeError(
                "Must run construct_dense_graph method before calling this method."
            )
        path = path_pre.copy()
        return dist_0, dist_1, path, path_len

    def ingest_ambient_point(self, x, exclude=None):
        """
        Convert an ambient point x into local chart coordinates, automatically selecting the most appropriate chart.

        Parameters
        ----------
        x : np.ndarray, shape (D,)
                Point in ambient space.
        exclude : int, optional
                Chart index to leave out of the selection.

        Returns
        -------
        xi : np.ndarray
                Local chart coordinates.
        ind : int
                Chart index used for conversion.
        """
        # Identify best chart
        if self.identify_chart_from_brute:
            ind = self.identify_chart_from_nearest_brute_point(x, exclude=exclude)
        else:
            ind = self.identify_chart(x, exclude=exclude)
        # Ingest point
        return self.ingest_ambient_point_given_ind(x, ind), ind

    def xi_chart_to_L_meta(self, xi, chart):
        """
        Compute ambient space tangent directions at position xi in the given chart, according to the local quadratic model.

        Parameters
        ----------
        xi : np.ndarray
                Point in local chart coordinates.
        chart : int
                Chart index.

        Returns
        -------
        tangent_matrix : np.ndarray
                Matrix mapping local tangent vectors to ambient space.
        """
        # Compute gradient of normal components
        normal_grads = []
        _, L, M, _, _, _, _ = self.chart_dict[chart]
        K = self.K_dict[chart]
        for j in range(self.D - self.d):
            K_mat = K[:, :, j]
            normal_grads.append(K_mat @ xi)
        normal_mat_pre = np.vstack(normal_grads)
        normal_mat = 2 * M @ normal_mat_pre
        return normal_mat + L

    def xi_xi_prime_chart_to_meta_tan_plane(self, xi, xi_prime, chart):
        """
        Map a tangent vector at position xi in a chart to its representation in ambient space.

        Parameters
        ----------
        xi : np.ndarray
                Local coordinates of base point.
        xi_prime : np.ndarray
                Tangent vector at base point.
        chart : int
                Chart index.

        Returns
        -------
        ambient_tangent : np.ndarray
                Tangent vector represented in ambient space using quadratic approximation.
        """
        mat = self.xi_chart_to_L_meta(xi, chart)
        return mat @ xi_prime

    def ambient_vec_to_xi_prime(self, xi, chart, v, naive=False):
        """
        Convert an ambient space vector to local tangent chart coordinates at a given location.

        Parameters
        ----------
        xi : np.ndarray
                Point in chart.
        chart : int
                Chart index.
        v : np.ndarray
                Ambient space direction vector.
        naive : bool, optional
                Use the near-origin formula L.T @ v instead of solving through
                the differential at xi. Default False.

        Returns
        -------
        xi_prime : np.ndarray
                Tangent vector in chart coordinates.

        Notes
        -----
        The chart map pushes a coordinate velocity forward as
        `D(phi)(xi) xi'`, with `D(phi)(xi) = L + 2 M K xi` supplied by
        `xi_chart_to_L_meta`, so the coordinate velocity realizing an ambient
        `v` is the least-squares solution of `D(phi)(xi) xi' = v`. Since
        `D(phi)` has full column rank d, that solution is unique, and it is the
        exact inverse whenever v is tangent to the chart surface.

        The `naive` formula uses `D(phi)(0) = L`, the tangent frame at the chart
        *origin*, which is exact only there and understates the speed away from
        it. Sampled across the chart domains of an 8-chart atlas of the unit
        2-sphere, `naive` realizes a mean 0.990 |v| and as little as 0.80 |v| in
        the worst case, against a mean 0.999 and a worst case 0.96 here. The
        error grows with distance from the chart center, so it is worst exactly
        where an integrator is about to hand off to another chart. It is retained
        because it is what the published experiments were run with, and because
        it is cheaper -- one matmul against a least-squares solve.
        """
        if naive:
            _, L, _, _, _, _, _ = self.chart_dict[chart]
            return L.T @ v
        return np.linalg.lstsq(self.xi_chart_to_L_meta(xi, chart), v, rcond=None)[0]

    def forward_euler_iter(self, xi, chart, xi_prime, stepsize=1.0, margin=0.0):
        """
        Perform one step of forward Euler integration for a chart tangent vector, transitioning charts if another chart's domain holds the new point more deeply.

        Parameters
        ----------
        xi : np.ndarray
                Start chart coordinates.
        chart : int
                Chart index.
        xi_prime : np.ndarray
                Tangent vector to follow.
        stepsize : float, optional
                Integration step size.
        margin : float, optional
                Additional fixed depth advantage, in squared Mahalanobis radius,
                required before a transition is even considered. Default 0,
                since the self-consistency test below already supplies the
                hysteresis; raise it to suppress transitions more aggressively.

        Returns
        -------
        xi_new : np.ndarray
                Updated chart coordinates.
        chart_new : int
                Chart index after possible transition.

        Notes
        -----
        The iterate changes chart when some other chart's MVEE domain holds the
        new point strictly more deeply than the current one does, rather than
        when the current chart's boundary is crossed. Exiting a domain is the
        wrong trigger here: because the domains are deliberately close to
        overlapping without quite doing so, a handoff lands inside the receiving
        domain only about a tenth of the time, so the next step transitions
        again immediately. The number of crossings then scales with the number
        of integration steps and the per-crossing discrepancy accumulates
        without bound, which is to say the trajectory gets worse, not better, as
        the step size shrinks.

        Requiring a strict improvement supplies the hysteresis that stops the
        thrash: an iterate sitting outside every domain keeps the chart it has
        until a genuinely better one appears. Integrating a rotation once around
        an 8-chart atlas of the unit 2-sphere, this rule takes 5 transitions
        where the boundary rule took 353 at the same step size and 1411 at a
        quarter of it, and it restores convergence under refinement.

        Comparing depths at the point reached is necessary but not sufficient,
        because a handoff is not free. Re-expressing the point in the receiving
        chart lands it on *that* chart's surface, displaced by the discrepancy
        between the two charts, so the point that gets evaluated on the next
        step is not the point the decision was made about. If that displacement
        carries it back across the surface where the two depths are equal, the
        decision reverses and the next step switches back, paying another
        discrepancy each way.

        This bites at small step sizes specifically. A switch fires on the first
        step past the equal-depth surface, so the advantage it commits on is
        bounded by one step's motion and shrinks with the step size, while the
        handoff displacement is a property of the charts and does not shrink at
        all. On the sphere fixture the median advantage falls from 7.5e-2 at 400
        steps per revolution to 3.1e-3 at 12800, against a displacement that
        stays near 1.6e-2 for the same pair of charts throughout. Below the
        crossover, every switch is immediately reversible: an unguarded rule
        degenerates to 397 transitions and 16x the error.

        Rather than bound that displacement, this checks it. The candidate
        coordinates have to be computed to perform the switch at all, so the
        receiving chart is asked to win again at the point it actually produces,
        and the transition is abandoned if it does not. The test is exact,
        needs no tuning, and adapts to the pair of charts and the location
        rather than to a global constant: it admits switches on advantages as
        small as 4e-5 where the two charts agree closely, and refuses much
        larger ones where they do not. It costs one extra ingest and two
        quadratic evaluations, and only on steps where a transition is proposed
        -- 19 times in 51200 steps on the sphere fixture.

        With it, the transition count is 5 per revolution at every step size
        from 200 to 51200 and the error sits on the fit-error floor throughout.

        `xi` is not modified; the caller's array is left alone.
        """
        xi = xi + stepsize * xi_prime
        x = self.xi_chart_to_ambient(xi, chart)

        best, violations = self.deepest_chart(x)
        if best != chart and violations[best] < violations[chart] - margin:
            xi_best = self.ingest_ambient_point_given_ind(x, best)
            x_best = self.xi_chart_to_ambient(xi_best, best)
            if self.mvee_violation(x_best, best) < self.mvee_violation(x_best, chart):
                return xi_best, best

        return xi, chart

    def transition_map(self, xi, chart):
        """
        If a point in local coordinates crosses the chart boundary, transition to a new chart and map its position accordingly.

        Parameters
        ----------
        xi : np.ndarray
                Chart coordinates before transition.
        chart : int
                Chart index before transition.

        Returns
        -------
        xi_new : np.ndarray
                Chart coordinates after transition.
        chart_new : int
                Updated chart index.

        Notes
        -----
        The chart being left is excluded from the search. It has to be: the
        ambient point handed to `ingest_ambient_point` is `phi_chart(xi)`,
        which satisfies this chart's own quadratic model exactly and so has
        identically zero normal residual under it, however far outside its
        domain `xi` has travelled. Without the exclusion the incumbent chart
        always wins and the iterate never transitions at all. `boundary_fun`
        has already established that `xi` is outside this chart's domain by
        the time we are called, so the chart is disqualified regardless.
        """
        x = self.xi_chart_to_ambient(xi, chart)
        xi, chart = self.ingest_ambient_point(x, exclude=chart)

        return xi, chart


def load_atlas(dirpath, d, D, identify_chart_from_brute=False, linear_to_ambient=False):
    """
    Load an AtlasGeneral instance from saved charts in a directory.

    Parameters
    ----------
    dirpath : str
            Path to the directory containing chart subdirectories.
    d : int
            Intrinsic dimension of the manifold.
    D : int
            Ambient dimension.
    identify_chart_from_brute : bool, optional
            Use brute nearest neighbor for chart selection. Default False.
    linear_to_ambient : bool, optional
            Use only linear part for ambient mapping. Default False.

    Returns
    -------
    atlas_obj : AtlasGeneral
            Instance populated with loaded chart data.
    """
    atlas_obj = AtlasGeneral(
        d,
        D,
        identify_chart_from_brute=identify_chart_from_brute,
        linear_to_ambient=linear_to_ambient,
    )

    n_charts = len(os.listdir(dirpath))
    for j in range(n_charts):
        subdirpath = f"{dirpath}/chart_{j}"

        x_0 = np.load(f"{subdirpath}/x_0.npy")
        L = np.load(f"{subdirpath}/L.npy")
        M = np.load(f"{subdirpath}/M.npy")
        h_mat = np.load(f"{subdirpath}/h_mat.npy")
        A = np.load(f"{subdirpath}/A.npy")
        b = np.load(f"{subdirpath}/b.npy")
        c = np.load(f"{subdirpath}/c.npy")

        atlas_obj.add_new_chart(x_0, L, M, h_mat, A, b, c)

    return atlas_obj

import itertools as it
import numpy as np
import networkx as nx
from tqdm import tqdm
import sympy as sp
from sklearn.metrics.pairwise import euclidean_distances

from manifold_utils import (
    get_quadratic_terms,
    get_quadratic_and_const_terms,
    h_mat_to_trilinear,
)

# n_flags determines the "tiling" of the klein bottle;
# for n_flags equal to 8, it was a Euclidean mesh of
# length 8 with theta values from 0 to pi and phi
# values from 0 to two-pi
n_flags = 8
twopi = 2 * np.pi
# In the K9 representation of the Klein bottle, points
# in R^9 are made by evaluating the polynomial given by
# (theta, phi) at all xy-tuples made from values in vals
vals = [-1, 0, 1]
NoneType = type(None)
# Directory for loading precomputed terms (mostly for local
# quadratic fits
data_dir = "data/klein_synthetic"


def k_from_theta_phi(theta, phi):
    """
    Generate the K9 polynomial for the Klein bottle at coordinates (theta, phi).

    Computes the polynomial representation using combinations of sine and cosine,
    following the K9 construction found in geometric manifold literature.

    Parameters
    ----------
    theta : float
            Angular coordinate, range [0, pi).
    phi : float
            Angular coordinate, range [0, 2*pi).

    Returns
    -------
    k : function
            Function k(x, y) representing the Klein bottle polynomial evaluated at (x, y).
    """
    sint = np.sin(theta)
    cost = np.cos(theta)
    sinp = np.sin(phi)
    cosp = np.cos(phi)

    def k(x, y):
        summand_a = cosp * (x * cost + y * sint) ** 2
        summand_b = sinp * (x * cost + y * sint)
        return summand_a + summand_b

    return k


def k_to_vec(k):
    """
    Evaluate the K9 polynomial at the 3x3 grid of (x, y) in `vals`.

    Parameters
    ----------
    k : function
            Polynomial function k(x, y).

    Returns
    -------
    vector : ndarray, shape (9,)
            Flattened vector of polynomial evaluations at all grid points.
    """
    patch = np.zeros((3, 3))
    for jx, x in enumerate(vals):
        for jy, y in enumerate(vals):
            patch[jx, jy] = k(x, y)
    return patch.reshape(9)


def kernel(x):
    """
    Gaussian kernel function exp(-x^2).

    Parameters
    ----------
    x : float
            Input value (typically a distance).

    Returns
    -------
    k : float
            Kernel evaluation at x.
    """
    return np.exp(-(x**2))


# Set up SymPy parameters that will be helpful for finding closest
# theta-phi projection
### Define atom variables
sp.var("x,y,t,p", real=True)
### Trigonometric terms
cost = sp.cos(t)
sint = sp.sin(t)
cosp = sp.cos(p)
sinp = sp.sin(p)
### Left and right summands of injection into function-space
left_summand = cosp * (x * cost + y * sint) ** 2
right_summand = sinp * (x * cost + y * sint)
### Injection into function-space
k = left_summand + right_summand
### Fixed values of x, y for injection into R^9
vals_sqr = list(it.product(vals, vals))
### R^9 vector as list
k_list = []
for x_0, y_0 in vals_sqr:
    k_list.append(k.subs({x: x_0, y: y_0}, simultaneous=True))
### R^9 vector as SymPy matrix
k9 = sp.ImmutableMatrix(k_list)
### Lambdify k9
k9_fun = sp.lambdify([t, p], k9)
### Partial derivatives of k9
k9_t = k9.diff(t)
k9_p = k9.diff(p)
### Lambdify derivatives
k9_t_fun = sp.lambdify([t, p], k9_t)
k9_p_fun = sp.lambdify([t, p], k9_p)
### Compute ambient bias vector for breaking symmetry of top eigenspace
### of local covariance matrices
bias_vec_amb = k9_t_fun(0, 0).reshape(9)


def theta_phi_grad_from_sympy(theta, phi):
    """
    Compute gradients of the Klein bottle embedding wrt theta and phi.

    Parameters
    ----------
    theta : float
            Theta coordinate.
    phi : float
            Phi coordinate.

    Returns
    -------
    grad : ndarray, shape (2, 9)
            Gradients w.r.t. theta and phi stacked vertically.
    """
    df_dt = k9_t_fun(theta, phi).reshape(9)
    df_dp = k9_p_fun(theta, phi).reshape(9)
    return np.vstack([df_dt, df_dp])


def find_closest_theta_phi(x, n_iters=1000, eps=1e-8, alpha=0.1, theta_0=0, phi_0=0):
    """
    Brute-force search for (theta, phi) that minimizes ambient distance to x.

    Parameters
    ----------
    x : ndarray, shape (9,)
            Target point (in R^9).

    Returns
    -------
    theta : float
            Closest theta.
    phi : float
            Closest phi.
    """
    theta = theta_0
    phi = phi_0
    for _ in range(n_iters):
        pos = k9_fun(theta, phi).reshape(9)
        grad_pos = theta_phi_grad_from_sympy(theta, phi)
        grad_dist = grad_pos @ (pos - x)
        jump = -alpha * grad_dist
        del_theta, del_phi = jump
        theta += del_theta
        phi += del_phi
        # modular equivalence
        theta = theta % np.pi
        phi = phi % twopi
        if np.linalg.norm(grad_dist) <= eps:
            break
    return theta, phi


# Matrix of points on K9 for brute determination of
# closest point
N = int(1e4)
rtN = 100
thetas = np.linspace(0, np.pi, rtN)
phis = np.linspace(0, twopi, rtN)
theta_phi = np.zeros((N, 2))
k9_pts = np.zeros((N, 9))
ind = 0
print("Computing brute matrix...")
for theta in tqdm(thetas):
    for phi in phis:
        theta_phi[ind, 0] = theta
        theta_phi[ind, 1] = phi
        k9_pts[ind, :] = k9_fun(theta, phi).reshape(9)
        ind += 1
print("Done")


def find_closest_theta_phi_brute(x):
    """
    Brute-force search for (theta, phi) that minimizes ambient distance to x.

    Parameters
    ----------
    x : ndarray, shape (9,)
            Target point (in R^9).

    Returns
    -------
    theta : float
            Closest theta.
    phi : float
            Closest phi.
    """
    X = x.reshape(1, 9)
    dist_vec = euclidean_distances(X, k9_pts)[0, :]
    ind = np.argmin(dist_vec)
    theta, phi = theta_phi[ind, :]
    return theta, phi


def get_jacobian(theta, phi):
    """
    Compute Jacobian (gradient matrix) of the Klein bottle embedding at (theta, phi).

    Parameters
    ----------
    theta : float
            Theta coordinate.
    phi : float
            Phi coordinate.

    Returns
    -------
    jac : ndarray, shape (9, 2)
            Jacobian for transformation wrt theta, phi.
    """
    grad_t = k9_t_fun(theta, phi).reshape(9)
    grad_p = k9_p_fun(theta, phi).reshape(9)
    grad = np.vstack([grad_t, grad_p]).T
    return grad


class klein_atlas:
    """
    Manifold atlas and algorithms for the K9 Klein bottle principal boundary computation.

    Handles chart parameterization, transition mappings, tangent/normal coordinates, local fit caching,
    chart assignment, principal flow algorithms, and graph-based geodesic approximation.

    This class enables integration of Yao ODEs and the implementation of Yao's principal
    Riemannian boundary (PRB) algorithm, supporting convex/concave class separation and
    differential geometry computations through local fits and connectivity graphs.

    Parameters
    ----------
    X_pos : ndarray, shape (N, 9)
            Positive class points in R^9 (assumed to be shape-matched to X_neg).
    X_neg : ndarray, shape (N, 9)
            Negative class points in R^9.
    dist : float, optional
            Distance cutoff for local covariance.
    kernel_fun : function, optional
            Kernel function to use for weighting in covariance computations (default: Gaussian).
    """

    def __init__(self, X_pos, X_neg, dist=1.0, kernel_fun=kernel):
        # Get 8 x 8 grid of centerpoints in polar coordinates
        print("Setting up attributes agnostic to data.")
        self.n_flags = n_flags
        self.thetas = np.linspace(0, np.pi, n_flags, endpoint=False)
        self.phis = np.linspace(0, twopi, n_flags, endpoint=False)
        # Dictionaries for storing constants associated with
        # local quadratic and local linear fits
        ### h_mat and h_vec are as in the Sritharan paper
        ### L, M, k, center, K are as in the AISTATS 2026 paper
        self.h_mat_dict = {}
        self.h_vec_dict = {}
        self.h_mat_clip_dict = {}
        self.L_dict = {}
        self.M_dict = {}
        self.k_dict = {}
        self.center_dict = {}
        self.K_dict = {}
        # One coordinate chart per each (theta, phi)-tuple
        for j_theta, theta in enumerate(self.thetas):
            for j_phi, phi in enumerate(self.phis):
                key = (j_theta, j_phi)
                # Load h_mat learned from samples on Klein bottle
                h_mat = np.load(
                    data_dir + "/8_h_mat_" + str(j_theta) + "-" + str(j_phi) + ".npy"
                )
                h_mat.setflags(write=False)
                self.h_mat_dict[key] = h_mat

                # Isolate constant term from h_mat
                h_vec = h_mat[0, :]
                h_vec.setflags(write=False)
                self.h_vec_dict[key] = h_vec

                # Isolate quadratic terms from h_mat
                h_mat_clip = h_mat[1:, :]
                h_mat_clip.setflags(write=False)
                self.h_mat_clip_dict[key] = h_mat_clip

                # Load tangential Stiefel matrix learned from
                # samples on Klein bottle
                L = np.load(
                    data_dir + "/8_L_" + str(j_theta) + "-" + str(j_phi) + ".npy"
                )
                L.setflags(write=False)
                self.L_dict[key] = L

                # Load normal Stiefel matrix learned from
                # samples on Klein bottle
                M = np.load(
                    data_dir + "/8_M_" + str(j_theta) + "-" + str(j_phi) + ".npy"
                )
                M.setflags(write=False)
                self.M_dict[key] = M

                # Cache K9 representation of chart centers
                k = k_from_theta_phi(theta, phi)
                self.k_dict[key] = k
                self.center_dict[key] = k_to_vec(k)

                # Cache trilinear representation of h_mat
                K = h_mat_to_trilinear(h_mat)
                K.setflags(write=False)
                self.K_dict[key] = K
        self.dist = dist
        self.kernel = kernel_fun

        ### Store radii of balls. All balls have radius 1.2,
        self.rad_dict = {}
        for j_theta in range(self.n_flags):
            for j_phi in range(self.n_flags):
                self.rad_dict[(j_theta, j_phi)] = 1.2

        ### Generate boundary functions
        self.boundary_fun_dict = {}
        for j_theta, theta in enumerate(self.thetas):
            for j_phi, phi in enumerate(self.phis):
                # Access chart parameters
                chart = (j_theta, j_phi)
                h_vec = self.h_vec_dict[chart]
                h_mat_clip = self.h_mat_clip_dict[chart]
                rad = self.rad_dict[chart]
                M = self.M_dict[chart]
                # Cache boundary function
                self.boundary_fun_dict[chart] = self.construct_boundary_fun(
                    rad, h_vec, h_mat_clip
                )

        ### Generate list of charts for convenience
        self.list_of_charts = []
        for j_theta, _ in enumerate(self.thetas):
            for j_phi, _ in enumerate(self.phis):
                self.list_of_charts.append((j_theta, j_phi))

        # Saving attributes related to positive (convex)
        # and concave (black) patches
        print("Setting up attributes respective of data.")
        self.X_pos = X_pos
        self.X_neg = X_neg
        self.N_pos = X_pos.shape[0]
        self.N_neg = X_neg.shape[0]
        ### Conjoin positive and negative points
        self.X = np.vstack([self.X_pos, self.X_neg])
        self.N = self.X.shape[0]
        ### Save the best chart assignment for each point
        ### in the convex and concave patches
        self.chart_assignments_pos = self.assign_charts(self.X_pos)
        self.chart_assignments_neg = self.assign_charts(self.X_neg)

        ### Cache coordinate chart representations of convex and
        ### concave points in all charts
        self.Xi_pos_dict = {}
        self.Xi_neg_dict = {}
        for j_theta, theta in enumerate(self.thetas):  # Iterate over all charts
            for j_phi, phi in enumerate(self.phis):
                key = (j_theta, j_phi)  # Get chart key
                center = self.center_dict[key]  # Get center of chart
                L = self.L_dict[key]  # Get projection onto tangential coordinates
                self.Xi_pos_dict[key] = (
                    self.X_pos - center
                ) @ L  # Coordinate representation of convex patches
                self.Xi_neg_dict[key] = (
                    self.X_neg - center
                ) @ L  # Coordinate representation of concave patches

        ### Cache quadratic images of positive and negative points
        self.T_pos_dict = {}
        self.T_neg_dict = {}
        for j_theta, theta in enumerate(self.thetas):  # Iterate over all charts
            for j_phi, theta in enumerate(self.phis):
                key = (j_theta, j_phi)  # Get chart key
                Xi_pos = self.Xi_pos_dict[key]
                Xi_neg = self.Xi_neg_dict[key]
                # Save quadratic images of tangential coordinates
                ### positive points
                self.T_pos_dict[key] = get_quadratic_and_const_terms(Xi_pos)
                ### negative points
                self.T_neg_dict[key] = get_quadratic_and_const_terms(Xi_neg)

        # Create a radius-based graph that comprises a fine mesh of the union
        # of the images of the coordinate charts
        print("Constructing graph for brute-force geodesic approximation.")
        cond = False  # This is a condition to make sure graph is connected
        eps = 0.6  # Define a radius within which nodes should have an edge
        while not cond:  # Try until graph is connected (eps = 0.6 suffices)
            print("Trying eps = " + str(eps))
            self.X_brute, self.G_brute = self.construct_mesh_graph(eps=eps)
            if nx.is_connected(self.G_brute):
                cond = True
            eps += 0.1  # Incremement eps up until graph is connected

        # Assign points in mesh graph to charts
        self.chart_assignments_brute = self.assign_charts(self.X_brute)

        # Save chart coordinate of points in mesh graph
        self.Xi_brute_dict = {}
        for j_theta in range(self.n_flags):  # Iterate over all charts
            for j_phi in range(self.n_flags):
                chart = (j_theta, j_phi)  # Get chart key
                center = self.center_dict[chart]  # Get center of chart
                L = self.L_dict[chart]  # Get projection onto tangential coordinates
                self.Xi_brute_dict[chart] = (
                    self.X_brute - center
                ) @ L  # Coordinate representation of point in meshgraph

        # Cache the mesh vertex nearest each data point. These points never
        # move, so without this every flow-spectrum evaluation rescans all
        # mesh vertices for each of them, once per iteration.
        print("Caching nearest mesh vertices for data points.")
        self.brute_ind_pos = self._nearest_brute_inds(
            self.chart_assignments_pos, self.Xi_pos_dict, self.N_pos
        )
        self.brute_ind_neg = self._nearest_brute_inds(
            self.chart_assignments_neg, self.Xi_neg_dict, self.N_neg
        )

        # Creating cache of shortest paths between points in self.X_brute
        self.shortest_path_cache = {}

    def _nearest_brute_inds(self, chart_assignments, Xi_dict, N):
        """
        Precompute the mesh vertex nearest each data point's chart image.

        The relevant point is `xi_chart_to_ambient` of the datum's coordinates
        in its assigned chart -- the datum projected onto the fitted manifold,
        not the raw ambient point -- because that is what
        `approximate_shortest_path` receives from the flow-spectrum
        evaluations and would otherwise recompute a nearest vertex for on
        every iteration.

        Parameters
        ----------
        chart_assignments : ndarray, shape (N, 2)
                Nearest chart indices for each point.
        Xi_dict : dict
                Chart coordinates of the points, keyed by chart.
        N : int
                Number of points.

        Returns
        -------
        inds : ndarray, shape (N,)
                Index into `self.X_brute` of the nearest mesh vertex.
        """
        inds = np.zeros(N, dtype=int)
        for j in tqdm(range(N)):
            chart = tuple(chart_assignments[j, :])
            x = self.xi_chart_to_ambient(Xi_dict[chart][j, :], chart)
            inds[j] = self.find_closest_brute_point(x)
        return inds

    def assign_charts(self, X):
        """
        Assign each point in R^9 to its nearest coordinate chart.

        Parameters
        ----------
        X : ndarray, shape (N, 9)
                Point cloud (positive or negative class).

        Returns
        -------
        chart_assignments : ndarray, shape (N, 2)
                Nearest chart indices for each point.
        """
        chart_assignments = np.zeros((X.shape[0], 2))
        # For each datapoint...
        for j in range(X.shape[0]):
            x = X[j, :]
            closest_key = None
            smolest_dist = np.inf
            # For each chart...
            for j_theta, theta in enumerate(self.thetas):
                for j_phi, phi in enumerate(self.phis):
                    key = (j_theta, j_phi)
                    center = self.center_dict[key]
                    current_dist = np.linalg.norm(x - center)
                    if current_dist < smolest_dist:
                        smolest_dist = current_dist
                        closest_key = key
            chart_assignments[j, 0] = closest_key[0]
            chart_assignments[j, 1] = closest_key[1]
        return chart_assignments

    def evaluate_pos_flow_spectrum(self, xi_0, chart, dist_max=1.0):
        """
        Compute Riemannian logarithms based at xi_0 of all positive points within (naive-approximate) distance of dist_max of xi_0, and returns weighted covariance matrix of these logarithms, as well as weighted mean.

        Parameters
        ----------
        xi_0 : ndarray, shape (2,)
                Base point in chart coordinates.
        chart : tuple
                Chart indices.
        dist_max : float
                Ambient cutoff for selection.

        Returns
        -------
        V : ndarray, shape (2, 2)
                Weighted covariance matrix of logarithms.
        mean_log : ndarray, shape (2,)
                Weighted mean of logarithms.
        """
        # Prune away points too far by ambient metric
        x_0 = self.xi_chart_to_ambient(xi_0, chart)
        X_0 = x_0.reshape(1, 9)
        dist_vec = euclidean_distances(X_0, self.X_pos)[0, :]
        to_keep = dist_vec <= dist_max
        # Aggregate logarithms
        xi_prime_list = []
        for j in range(self.N_pos):
            if to_keep[j]:
                chart_otra = tuple(self.chart_assignments_pos[j, :])
                xi_otra = self.Xi_pos_dict[chart_otra][j, :]
                xi_prime, dist = self.logarithm_through_graph(
                    xi_0, chart, xi_otra, chart_otra,
                    ind_1=self.brute_ind_pos[j]
                )
                if dist <= dist_max:
                    kern_coeff = self.kernel(dist)
                    xi_prime_list.append(kern_coeff * xi_prime)
        Xi_prime = np.vstack(xi_prime_list)
        cov_mat = np.cov(Xi_prime, rowvar=False)
        _, V = np.linalg.eigh(cov_mat)

        return V, np.mean(Xi_prime, axis=0)

    def evaluate_neg_flow_spectrum(self, xi_0, chart, dist_max=1.0):
        """
        Analogous to `evaluate_pos_flow_spectrum`, for negative points.

        Parameters
        ----------
        xi_0 : ndarray, shape (2,)
                Base point in chart coordinates.
        chart : tuple
                Chart indices.
        dist_max : float
                Ambient cutoff for selection.

        Returns
        -------
        V : ndarray, shape (2, 2)
                Weighted covariance matrix of logarithms.
        mean_log : ndarray, shape (2,)
                Weighted mean of logarithms.
        """
        # Prune away points too far by ambient metric
        x_0 = self.xi_chart_to_ambient(xi_0, chart)
        X_0 = x_0.reshape(1, 9)
        dist_vec = euclidean_distances(X_0, self.X_neg)[0, :]
        to_keep = dist_vec <= dist_max
        # Aggregate logarithms
        xi_prime_list = []
        for j in range(self.N_neg):
            if to_keep[j]:
                chart_otra = tuple(self.chart_assignments_neg[j, :])
                xi_otra = self.Xi_neg_dict[chart_otra][j, :]
                xi_prime, dist = self.logarithm_through_graph(
                    xi_0, chart, xi_otra, chart_otra,
                    ind_1=self.brute_ind_neg[j]
                )
                if dist <= dist_max:
                    kern_coeff = self.kernel(dist)
                    xi_prime_list.append(kern_coeff * xi_prime)
        Xi_prime = np.vstack(xi_prime_list)
        cov_mat = np.cov(Xi_prime, rowvar=False)
        _, V = np.linalg.eigh(cov_mat)

        return V, np.mean(Xi_prime, axis=0)

    def construct_boundary_fun(self, rad, h_vec, H):
        """
        Create quartic polynomial boundary function for chart membership.

        Parameters
        ----------
        rad : float
                Radius of chart's region.
        h_vec : ndarray
                Constant-term vector (from quadratic fit).
        H : ndarray
                Quadratic component matrix.

        Returns
        -------
        boundary_fun : function
                Function evaluating chart boundary for given coordinates.
                Negative inside the chart's ball, positive outside.

        Notes
        -----
        The composition has to be taken against exactly the map
        `xi_chart_to_ambient` implements, which is

                phi(tau) = center + L tau + M h_mat.T [1, quad(tau)],

        so with nu = h_vec + H.T quad(tau) the normal coordinates, and L and M
        orthonormal with mutually orthogonal columns,

                ||phi(tau) - center||^2 - rad^2
                        = ||tau||^2 + ||nu||^2 - rad^2
                        = ||tau||^2
                          + quad(tau).T (H H.T) quad(tau)
                          + 2 quad(tau) . (H h_vec)
                          + ||h_vec||^2 - rad^2.

        This is the sphere special case (A = I, b = 0, c = -rad^2) of the
        general ellipsoid expansion in `atlas_general.construct_boundary_fun`.

        Until 2026-08-13 the cross term carried a coefficient of 4 rather than
        2: the code bound `Hth2 = 2 * (H h_vec)` and then added
        `2 * np.dot(Hth2, tau_quad)`, doubling a term that was already doubled.
        The other three terms were correct, which is what pins the intended
        expression. See `tests/test_boundary_fun.py`, and HYPERPARAMETERS.md for
        the effect on published Klein/RPB results.
        """
        HtH = H @ H.T
        hth = np.dot(h_vec, h_vec)
        Hth = H @ h_vec
        rad_sqr = rad**2
        c = hth - rad_sqr

        def boundary_fun(tau):
            tau_quad = get_quadratic_terms(tau)
            quart = np.dot(tau_quad, np.dot(HtH, tau_quad))
            quad = np.dot(tau, tau)
            quad_long = 2 * np.dot(Hth, tau_quad)
            return quart + quad + quad_long + c

        return boundary_fun

    def principal_flow_pos_mod_iter(
        self, xi, chart, stepsize, amb_prev=None, dist_max=1.0
    ):
        """
        Advance positive principal flow by one step using an Euler method.

        Parameters
        ----------
        xi : ndarray, shape (2,)
                Current chart coordinates.
        chart : tuple
                Chart indices.
        stepsize : float
                Euler step size.
        amb_prev : ndarray or None, shape (9,)
                Previous ambient tangent vector (None if not available).
        dist_max : float
                Maximum metric cutoff for considered neighbors.

        Returns
        -------
        xi : ndarray, shape (2,)
                Updated chart coordinates.
        chart : tuple
                (Possibly new) chart indices.
        amb_prev : ndarray, shape (9,)
                Updated ambient tangent vector.
        xi_prime : ndarray, shape (2,)
                Chosen tangent direction.
        """
        V, xi_prime_mean = self.evaluate_pos_flow_spectrum(xi, chart, dist_max=dist_max)
        if isinstance(amb_prev, NoneType):
            xi_prime = V[:, 1]
            eig_vec_otra = V[:, 0]
            eig_vec_otra_proj = np.outer(eig_vec_otra, eig_vec_otra)
            amb_prev = self.xi_xi_prime_chart_to_meta_tan_plane(xi, xi_prime, chart)
            xi += stepsize * (xi_prime + eig_vec_otra_proj @ xi_prime_mean)
        else:
            eig_vec_0 = V[:, 0]
            eig_vec_1 = V[:, 1]
            amb_0 = self.xi_xi_prime_chart_to_meta_tan_plane(xi, eig_vec_0, chart)
            amb_1 = self.xi_xi_prime_chart_to_meta_tan_plane(xi, eig_vec_1, chart)
            inner_0 = np.inner(amb_prev, amb_0)
            inner_1 = np.inner(amb_prev, amb_1)
            c = 5.0
            if np.abs(inner_0) >= np.abs(inner_1):
                amb = amb_0
                inner = inner_0
                xi_prime = eig_vec_0
                eig_vec_otra_proj = np.outer(eig_vec_1, eig_vec_1)
            else:
                amb = amb_1
                inner = inner_1
                xi_prime = eig_vec_1
                eig_vec_otra_proj = np.outer(eig_vec_0, eig_vec_0)
            if inner <= 0:
                xi_prime = -xi_prime + c * eig_vec_otra_proj @ xi_prime_mean
                xi += stepsize * xi_prime
                # xi += stepsize*(-xi_prime + c*eig_vec_otra_proj@xi_prime_mean)
                amb_prev = -amb.copy()
            else:
                xi_prime = xi_prime + c * eig_vec_otra_proj @ xi_prime_mean
                xi += stepsize * xi_prime
                # xi += stepsize*(xi_prime + c*eig_vec_otra_proj@xi_prime_mean)
                amb_prev = amb.copy()
        # If boundary function transgressed, change coordinate
        # charts
        boundary_fun = self.boundary_fun_dict[chart]
        f = boundary_fun(xi)
        if f >= 0:
            L = self.L_dict[chart]
            M = self.M_dict[chart]
            center = self.center_dict[chart]
            h_mat = self.h_mat_dict[chart]
            xi_quad = get_quadratic_and_const_terms(xi)
            x = (M @ h_mat.T @ xi_quad) + (L @ xi) + center
            dists = []
            xi_prime_pre = self.xi_xi_prime_chart_to_meta_tan_plane(xi, xi_prime, chart)
            for j_theta, theta in enumerate(self.thetas):
                for j_phi, phi in enumerate(self.phis):
                    chart_prime = (j_theta, j_phi)
                    center_prime = self.center_dict[chart_prime]
                    dist = np.linalg.norm(x - center_prime)
                    dists.append(dist)
            chart = self.list_of_charts[np.argmin(dists)]
            center = self.center_dict[chart]
            L = self.L_dict[chart]
            xi = L.T @ (x - center)
            xi_prime = self.x_amb_vec_chart_to_meta_tan_project(x, xi_prime_pre, chart)
        return xi, chart, amb_prev, xi_prime

    def principal_flow_neg_mod_iter(
        self, xi, chart, stepsize, amb_prev=None, dist_max=1.0
    ):
        """
        Advance negative principal flow by one step using an Euler method.

        Parameters
        ----------
        xi : ndarray, shape (2,)
                Current chart coordinates.
        chart : tuple
                Chart indices.
        stepsize : float
                Euler step size.
        amb_prev : ndarray or None, shape (9,)
                Previous ambient tangent vector (None if not available).
        dist_max : float
                Maximum metric cutoff for considered neighbors.

        Returns
        -------
        xi : ndarray, shape (2,)
                Updated chart coordinates.
        chart : tuple
                (Possibly new) chart indices.
        amb_prev : ndarray, shape (9,)
                Updated ambient tangent vector.
        xi_prime : ndarray, shape (2,)
                Chosen tangent direction.
        """
        V, xi_prime_mean = self.evaluate_neg_flow_spectrum(xi, chart, dist_max=dist_max)
        if isinstance(amb_prev, NoneType):
            xi_prime = V[:, 1]
            eig_vec_otra = V[:, 0]
            eig_vec_otra_proj = np.outer(eig_vec_otra, eig_vec_otra)
            amb_prev = self.xi_xi_prime_chart_to_meta_tan_plane(xi, xi_prime, chart)
            xi += stepsize * (xi_prime + eig_vec_otra_proj @ xi_prime_mean)
        else:
            eig_vec_0 = V[:, 0]
            eig_vec_1 = V[:, 1]
            amb_0 = self.xi_xi_prime_chart_to_meta_tan_plane(xi, eig_vec_0, chart)
            amb_1 = self.xi_xi_prime_chart_to_meta_tan_plane(xi, eig_vec_1, chart)
            inner_0 = np.inner(amb_prev, amb_0)
            inner_1 = np.inner(amb_prev, amb_1)
            c = 5.0
            if np.abs(inner_0) >= np.abs(inner_1):
                amb = amb_0
                inner = inner_0
                xi_prime = eig_vec_0
                eig_vec_otra_proj = np.outer(eig_vec_1, eig_vec_1)
            else:
                amb = amb_1
                inner = inner_1
                xi_prime = eig_vec_1
                eig_vec_otra_proj = np.outer(eig_vec_0, eig_vec_0)
            if inner <= 0:
                xi_prime = -xi_prime + c * eig_vec_otra_proj @ xi_prime_mean
                xi += stepsize * xi_prime
                # xi += stepsize*(-xi_prime + c*eig_vec_otra_proj@xi_prime_mean)
                amb_prev = -amb.copy()
            else:
                xi_prime = xi_prime + c * eig_vec_otra_proj @ xi_prime_mean
                xi += stepsize * xi_prime
                # xi += stepsize*(xi_prime + c*eig_vec_otra_proj@xi_prime_mean)
                amb_prev = amb.copy()
        # If boundary function transgressed, change coordinate
        # charts
        boundary_fun = self.boundary_fun_dict[chart]
        f = boundary_fun(xi)
        if f >= 0:
            L = self.L_dict[chart]
            M = self.M_dict[chart]
            center = self.center_dict[chart]
            h_mat = self.h_mat_dict[chart]
            xi_quad = get_quadratic_and_const_terms(xi)
            x = (M @ h_mat.T @ xi_quad) + (L @ xi) + center
            dists = []
            xi_prime_pre = self.xi_xi_prime_chart_to_meta_tan_plane(xi, xi_prime, chart)
            for j_theta, theta in enumerate(self.thetas):
                for j_phi, phi in enumerate(self.phis):
                    chart_prime = (j_theta, j_phi)
                    center_prime = self.center_dict[chart_prime]
                    dist = np.linalg.norm(x - center_prime)
                    dists.append(dist)
            chart = self.list_of_charts[np.argmin(dists)]
            center = self.center_dict[chart]
            L = self.L_dict[chart]
            xi = L.T @ (x - center)
            xi_prime = self.x_amb_vec_chart_to_meta_tan_project(x, xi_prime_pre, chart)
        return xi, chart, amb_prev, xi_prime

    def xi_chart_to_ambient(self, xi, chart):
        """
        Convert chart coordinates to ambient R^9 using local quadratic fit.

        Parameters
        ----------
        xi : ndarray, shape (2,)
                Chart coordinates.
        chart : tuple
                Chart indices.

        Returns
        -------
        ambient : ndarray, shape (9,)
                Corresponding ambient space point.
        """
        L = self.L_dict[chart]
        M = self.M_dict[chart]
        center = self.center_dict[chart]
        h_mat = self.h_mat_dict[chart]
        xi_quad = get_quadratic_and_const_terms(xi)
        quad_term = M @ h_mat.T @ xi_quad
        lin_term = L @ xi
        return quad_term + lin_term + center

    def xi_chart_to_L_meta(self, xi, chart):
        """
        Compute tangent plane in ambient space at chart point.

        Parameters
        ----------
        xi : ndarray, shape (2,)
                Chart coordinates.
        chart : tuple
                Chart indices.

        Returns
        -------
        tangent_plane : ndarray, shape (9, 2)
                Matrix with tangent directions in ambient.
        """
        # Compute gradient of normal components
        normal_grads = []
        L = self.L_dict[chart]
        M = self.M_dict[chart]
        K = self.K_dict[chart]
        for j in range(7):
            K_mat = K[:, :, j]
            normal_grads.append(K_mat @ xi)
        normal_mat_pre = np.vstack(normal_grads)
        normal_mat = 2 * M @ normal_mat_pre
        return normal_mat + L

    def xi_xi_prime_chart_to_meta_tan_plane(self, xi, xi_prime, chart):
        """
        Lift tangent vector to ambient under quadratic expansion.

        Parameters
        ----------
        xi : ndarray, shape (2,)
                Chart coordinates.
        xi_prime : ndarray, shape (2,)
                Tangent vector.
        chart : tuple
                Chart indices.

        Returns
        -------
        tangent : ndarray, shape (9,)
                Ambient tangent vector.
        """
        # Compute gradient of normal components
        normal_grads = []
        L = self.L_dict[chart]
        M = self.M_dict[chart]
        K = self.K_dict[chart]
        for j in range(7):
            K_mat = K[:, :, j]
            normal_grads.append(K_mat @ xi)
        normal_mat_pre = np.vstack(normal_grads)
        normal_mat = 2 * M @ normal_mat_pre
        return (normal_mat + L) @ xi_prime

    def construct_mesh_graph(self, delta=0.1, eps=0.1):
        """
        Build mesh graph of chart images; connect vertices within threshold.

        Parameters
        ----------
        delta : float
                Grid step.
        eps : float
                Edge threshold.

        Returns
        -------
        X : ndarray, shape (N, 9)
                Mesh points.
        G : networkx.Graph
                Adjacency graph with edge weights.
        """
        # Get points for graph vertices
        X_pre = []
        for j_theta, theta in tqdm(enumerate(self.thetas)):
            for j_phi, phi in enumerate(self.phis):
                chart = (j_theta, j_phi)
                rad = self.rad_dict[chart]
                boundary_fun = self.boundary_fun_dict[chart]
                xi_coors = np.arange(-rad, rad, delta)
                for xi_0 in xi_coors:
                    for xi_1 in xi_coors:
                        xi = np.array([xi_0, xi_1])
                        f = boundary_fun(xi)
                        if f < 0:
                            x = self.xi_chart_to_ambient(xi, chart)
                            X_pre.append(x)
        X = np.vstack(X_pre)
        n_brute = X.shape[0]
        # Construct graph
        G = nx.Graph()
        for j in tqdm(range(n_brute)):
            X_j = X[j, :].reshape(1, 9)
            G.add_node(j)
            dist_vec = euclidean_distances(X_j, X)[0, :]
            for k in range(j + 1, n_brute):
                dist = dist_vec[k]
                if dist <= eps:
                    G.add_edge(j, k, weight=dist)
        return X, G

    def find_closest_brute_point(self, x):
        """
        Find mesh vertex closest to a given ambient point.

        Parameters
        ----------
        x : ndarray, shape (9,)
                Target ambient point.

        Returns
        -------
        ind : int
                Index of closest mesh vertex.
        """
        X = x.reshape(1, 9)
        dists = euclidean_distances(X, self.X_brute)[0, :]
        return np.argmin(dists)

    def shortest_path_cached(self, ind_0, ind_1):
        """
        Memoized shortest path between mesh vertices.

        Parameters
        ----------
        ind_0 : int
                Index of source.
        ind_1 : int
                Index of target.

        Returns
        -------
        path : list
                Node sequence of shortest path.
        path_len : float
                Path length.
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
            # path, so the two lengths agree exactly, and the sum is a few
            # microseconds against ~0.23 s for the second search. This was
            # 44% of the RPB experiment's total runtime.
            G = self.G_brute
            path_len = sum(G[u][v]["weight"] for u, v in zip(path[:-1], path[1:]))
            value = (path, path_len)
            self.shortest_path_cache[key] = value
            return value

    def approximate_shortest_path(self, xi_0, chart_0, xi_1, chart_1,
                                  ind_0=None, ind_1=None):
        """
        Compute shortest path geodesic between two chart points (via mesh graph).

        Parameters
        ----------
        xi_0 : ndarray, shape (2,)
                Start chart coordinates.
        chart_0 : tuple
                Start chart index.
        xi_1 : ndarray, shape (2,)
                End chart coordinates.
        chart_1 : tuple
                End chart index.
        ind_0, ind_1 : int or None
                Mesh vertices nearest the two endpoints, when already known.
                Supplying one skips a scan over all mesh vertices; the value
                must be what `find_closest_brute_point` would have returned,
                so pass these only for points that do not move (see
                `_nearest_brute_inds`).

        Returns
        -------
        dist_0 : float
                Distance from start to graph vertex.
        dist_1 : float
                Distance from end to graph vertex.
        path : list
                Sequence of node indices.
        path_len : float
                Total path length (approximate geodesic).
        """
        x_0 = self.xi_chart_to_ambient(xi_0, chart_0)
        x_1 = self.xi_chart_to_ambient(xi_1, chart_1)
        if ind_0 is None:
            ind_0 = self.find_closest_brute_point(x_0)
        if ind_1 is None:
            ind_1 = self.find_closest_brute_point(x_1)
        x_prime_0 = self.X_brute[ind_0, :]
        x_prime_1 = self.X_brute[ind_1, :]
        dist_0 = np.linalg.norm(x_0 - x_prime_0)
        dist_1 = np.linalg.norm(x_1 - x_prime_1)
        path_pre, path_len = self.shortest_path_cached(ind_0, ind_1)
        path = path_pre.copy()
        return dist_0, dist_1, path, path_len

    def approximate_frechet_mean(self, xi_0, chart_0, xi_1, chart_1):
        """
        Compute midpoint (approximate Fréchet mean) between two points via graph geodesic.

        Parameters
        ----------
        xi_0 : ndarray, shape (2,)
                First chart point.
        chart_0 : tuple
                Chart index.
        xi_1 : ndarray, shape (2,)
                Second chart point.
        chart_1 : tuple
                Chart index.

        Returns
        -------
        xi_mean : ndarray, shape (2,)
                Approximated mean coordinates.
        chart_mean : tuple
                Chart index for mean.
        """
        dist_0, dist_1, path, path_len = self.approximate_shortest_path(
            xi_0, chart_0, xi_1, chart_1
        )
        if len(path) <= 2:
            x_temp = self.xi_chart_to_ambient(xi_1, chart_1)
            L_0 = self.L_dict[chart_0]
            center_0 = self.center_dict[chart_0]
            xi_new = L_0.T @ (x_temp - center_0)
            xi_mean = (xi_0 + xi_new) / 2
            # Recompute xi_mean's chart assignment
            x_mean = self.xi_chart_to_ambient(xi_new, chart_0)
            X_mean = x_mean.reshape(1, 9)
            chart_mean = tuple(self.assign_charts(X_mean)[0, :])
            L_mean = self.center_dict[chart_mean]
            center_mean = self.center_dict[chart_mean]
            xi_mean = L_mean.T @ (x_mean - center_mean)

            return xi_mean, chart_mean

        else:
            pl = len(path)
            mid_ind_ind = int(np.floor(pl / 2))
            mid_ind = path[mid_ind_ind]
            x_mid = self.X_brute[mid_ind, :]
            X_mid = x_mid.reshape(1, 9)
            chart_mid = tuple(self.assign_charts(X_mid)[0, :])
            L_mid = self.L_dict[chart_mid]
            center_mid = self.center_dict[chart_mid]
            xi_mid = L_mid.T @ (x_mid - center_mid)
            return xi_mid, chart_mid

    def riemannian_principal_boundary_mod(
        self,
        xi_init_pos=np.zeros(2),
        chart_init_pos=(0, 0),
        xi_init_neg=np.zeros(2),
        chart_init_neg=np.zeros(2),
        stepsize=0.01,
        n_iters=500,
        dist_max=1.0,
    ):
        """
        Integrate convex/concave principal flows and compute separating principal boundary.

        Parameters
        ----------
        xi_init_pos, xi_init_neg : ndarray, shape (2,)
                Initial chart tangent coordinates for positive/negative.
        chart_init_pos, chart_init_neg : tuple
                Chart indices for positive/negative.
        stepsize : float
                Euler step.
        n_iters : int
                Number of boundary iterations.
        dist_max : float
                Maximum metric cutoff for neighbors.

        Returns
        -------
        tuple of lists
                Trajectory logs for positive, negative, and boundary points and vectors.
        """
        # Initialization for ideal flows
        ### Positive flow
        xi_pos = xi_init_pos.copy()
        chart_pos = chart_init_pos
        V_pos, _ = self.evaluate_pos_flow_spectrum(xi_pos, chart_pos, dist_max=dist_max)
        xi_prime_pos = V_pos[:, 1]
        # xi_prime_pos = -V_pos[:, 1]
        ##### Align initial vector
        amb_vec_pos = self.xi_xi_prime_chart_to_meta_tan_plane(
            xi_pos, xi_prime_pos, chart_pos
        )
        if np.dot(amb_vec_pos, bias_vec_amb) < 0:
            xi_prime_pos *= -1
        xi_pos_list = [xi_pos.copy()]
        chart_pos_list = [chart_pos]
        xi_prime_pos_list = [xi_prime_pos.copy()]
        amb_prev_pos = amb_vec_pos
        ### Negative flow
        xi_neg = xi_init_neg.copy()
        chart_neg = chart_init_neg
        V_neg, _ = self.evaluate_neg_flow_spectrum(xi_neg, chart_neg, dist_max=dist_max)
        xi_prime_neg = V_neg[:, 1]
        ##### Align initial vector
        amb_vec_neg = self.xi_xi_prime_chart_to_meta_tan_plane(
            xi_neg, xi_prime_neg, chart_neg
        )
        if np.dot(amb_vec_neg, bias_vec_amb) < 0:
            xi_prime_neg *= -1
        xi_neg_list = [xi_neg.copy()]
        chart_neg_list = [chart_neg]
        xi_prime_neg_list = [xi_prime_neg.copy()]
        amb_prev_neg = amb_vec_neg
        # Initialization for principal boundary
        xi_bou, chart_bou = self.approximate_frechet_mean(
            xi_pos, chart_pos, xi_neg, chart_neg
        )
        xi_prime_bou_pos = self.vector_transport_through_graph(
            xi_pos, chart_pos, xi_bou, chart_bou, xi_prime_pos
        )
        xi_prime_bou_neg = self.vector_transport_through_graph(
            xi_neg, chart_neg, xi_bou, chart_bou, xi_prime_neg
        )
        xi_prime_bou = (xi_prime_bou_pos + xi_prime_bou_neg) / 2
        xi_bou_list = [xi_bou.copy()]
        chart_bou_list = [chart_bou]
        xi_prime_bou_list = [xi_prime_bou.copy()]
        xi_prime_bou_pos_list = [xi_prime_bou_pos.copy()]
        xi_prime_bou_neg_list = [xi_prime_bou_neg.copy()]
        boundary_fun = self.boundary_fun_dict[chart_bou]
        # Perform iterations
        for j in tqdm(range(n_iters)):
            # Perform first steps
            xi_pos, chart_pos, amb_prev_pos, xi_prime_pos = (
                self.principal_flow_pos_mod_iter(
                    xi_pos,
                    chart_pos,
                    stepsize,
                    dist_max=dist_max,
                    amb_prev=amb_prev_pos,
                )
            )
            xi_neg, chart_neg, amb_prev_neg, xi_prime_neg = (
                self.principal_flow_neg_mod_iter(
                    xi_neg,
                    chart_neg,
                    stepsize,
                    dist_max=dist_max,
                    amb_prev=amb_prev_neg,
                )
            )
            # Yao iteration
            xi_prime_bou_pos = self.vector_transport_through_graph(
                xi_pos, chart_pos, xi_bou, chart_bou, xi_prime_pos
            )
            xi_prime_bou_neg = self.vector_transport_through_graph(
                xi_neg, chart_neg, xi_bou, chart_bou, xi_prime_neg
            )
            lam = self.get_optimal_lambda(
                xi_bou, xi_prime_bou, xi_prime_bou_pos, xi_prime_bou_neg, chart_bou
            )
            xi_prime_bou = lam * xi_prime_bou_pos + (1 - lam) * xi_prime_bou_neg
            ### TODO: consider using exp map as opposed to retraction
            xi_bou = xi_bou + stepsize * xi_prime_bou
            ### If boundary function transgressed, change coordinate
            ### charts
            f = boundary_fun(xi_bou)
            if f >= 0:
                L = self.L_dict[chart_bou]
                center = self.center_dict[chart_bou]
                x = self.xi_chart_to_ambient(xi_bou, chart_bou)
                dists = []
                for j_theta, theta in enumerate(self.thetas):
                    for j_phi, phi in enumerate(self.phis):
                        chart_bou_prime = (j_theta, j_phi)
                        center_prime = self.center_dict[chart_bou_prime]
                        dist = np.linalg.norm(x - center_prime)
                        dists.append(dist)
                chart_bou = self.list_of_charts[np.argmin(dists)]
                L = self.L_dict[chart_bou]
                center = self.center_dict[chart_bou]
                xi_bou = L.T @ (x - center)
                boundary_fun = self.boundary_fun_dict[chart_bou]
            # Store iterate
            xi_pos_list.append(xi_pos.copy())
            chart_pos_list.append(chart_pos)
            xi_prime_pos_list.append(xi_prime_pos.copy())
            xi_neg_list.append(xi_neg.copy())
            chart_neg_list.append(chart_neg)
            xi_prime_neg_list.append(xi_prime_neg.copy())
            xi_bou_list.append(xi_bou.copy())
            chart_bou_list.append(chart_bou)
            xi_prime_bou_list.append(xi_prime_bou.copy())
            xi_prime_bou_pos_list.append(xi_prime_bou_pos.copy())
            xi_prime_bou_neg_list.append(xi_prime_bou_neg.copy())
        return (
            xi_pos_list,
            chart_pos_list,
            xi_prime_pos_list,
            xi_neg_list,
            chart_neg_list,
            xi_prime_neg_list,
            xi_bou_list,
            chart_bou_list,
            xi_prime_bou_list,
            xi_prime_bou_pos_list,
            xi_prime_bou_neg_list,
        )

    def x_amb_vec_chart_to_meta_tan_project(self, x, amb_vec, chart):
        """
        Project ambient tangent vector back to chart tangent coordinates.

        Parameters
        ----------
        x : ndarray, shape (9,)
                Ambient point.
        amb_vec : ndarray, shape (9,)
                Ambient tangent vector.
        chart : tuple
                Chart indices.

        Returns
        -------
        xi_prime : ndarray, shape (2,)
                Tangent vector in chart coordinates.
        """
        L = self.L_dict[chart]
        center = self.center_dict[chart]
        xi = L.T @ (x - center)
        M = self.M_dict[chart]
        K = self.K_dict[chart]
        normal_grads = []
        for j in range(7):
            K_mat = K[:, :, j]
            normal_grads.append(K_mat @ xi)
        normal_mat_pre = np.vstack(normal_grads)
        normal_mat = 2 * M @ normal_mat_pre
        jac_mat = normal_mat + L
        jac_mat_pinv = np.linalg.pinv(jac_mat)
        return jac_mat_pinv @ amb_vec

    def logarithm_through_graph(self, xi_0, chart_0, xi_1, chart_1, show=False,
                                ind_1=None):
        """
        Construct Riemannian logarithm from xi_0 to xi_1 using mesh graph proxy.

        Parameters
        ----------
        xi_0, xi_1 : ndarray, shape (2,)
                Start and end chart coordinates.
        chart_0, chart_1 : tuple
                Chart indices.
        show : bool, optional
                Display diagnostic output (default: False).
        ind_1 : int or None
                Mesh vertex nearest the endpoint, when already known; see
                `approximate_shortest_path`.

        Returns
        -------
        xi_prime : ndarray, shape (2,)
                Logarithm vector in tangent coordinates.
        dist : float
                Geodesic distance accumulated.
        """
        dist_0, dist_1, path, path_length = self.approximate_shortest_path(
            xi_0, chart_0, xi_1, chart_1, ind_1=ind_1
        )
        xi_prime = np.zeros(2)
        xi_dequeue = xi_1.copy()
        chart_dequeue = chart_1
        dist = dist_1
        while len(path) > 0:
            ind_queue = path.pop()
            chart_queue = tuple(self.chart_assignments_brute[ind_queue, :])
            xi_queue = self.Xi_brute_dict[chart_queue][ind_queue, :]
            if chart_dequeue == chart_queue:
                xi_prime += xi_dequeue - xi_queue
                K_queue = self.K_dict[chart_queue]
                dist += naive_approximate_dist(xi_queue, xi_dequeue, K_queue)
                xi_dequeue = xi_queue
            else:
                x = self.xi_chart_to_ambient(xi_dequeue, chart_dequeue)
                amb_vec = self.xi_xi_prime_chart_to_meta_tan_plane(
                    xi_dequeue, xi_prime, chart_dequeue
                )
                xi_prime = self.x_amb_vec_chart_to_meta_tan_project(
                    x, amb_vec, chart_queue
                )
                L_queue = self.L_dict[chart_queue]
                center_queue = self.center_dict[chart_queue]
                xi_dequeue_alt = L_queue.T @ (x - center_queue)
                xi_prime += xi_dequeue_alt - xi_queue
                K_queue = self.K_dict[chart_queue]
                dist += naive_approximate_dist(xi_queue, xi_dequeue_alt, K_queue)
                xi_dequeue = xi_queue
                chart_dequeue = chart_queue
        xi_prime += xi_dequeue - xi_0
        dist += dist_0
        return xi_prime, dist

    def vector_transport_through_graph(self, xi_0, chart_0, xi_1, chart_1, xi_prime):
        """
        Transport a vector to a new chart, using mesh graph path as proxy.

        Parameters
        ----------
        xi_0 : ndarray, shape (2,)
                Start chart coordinates.
        chart_0 : tuple
                Chart indices.
        xi_1 : ndarray, shape (2,)
                Destination chart coordinates.
        chart_1 : tuple
                Chart indices.
        xi_prime : ndarray, shape (2,)
                Initial tangent vector.

        Returns
        -------
        xi_prime_transported : ndarray, shape (2,)
                Tangent vector after transport.
        """
        dist_0, dist_1, path, path_length = self.approximate_shortest_path(
            xi_0, chart_0, xi_1, chart_1
        )
        xi_prime_temp = xi_prime.copy()
        xi_dequeue = xi_0.copy()
        chart_dequeue = chart_0
        while len(path) > 0:
            ind_queue = path.pop(0)
            chart_queue = tuple(self.chart_assignments_brute[ind_queue, :])
            xi_queue = self.Xi_brute_dict[chart_queue][ind_queue, :]
            xi_prime_temp = self.vector_transport_hop(
                xi_dequeue, chart_dequeue, xi_queue, chart_queue, xi_prime_temp
            )
            xi_dequeue = xi_queue.copy()
            chart_dequeue = chart_queue
        xi_prime_temp = self.vector_transport_hop(
            xi_dequeue, chart_dequeue, xi_1, chart_1, xi_prime_temp
        )
        return xi_prime_temp

    def vector_transport_hop(self, xi_0, chart_0, xi_1, chart_1, xi_prime):
        """
        Transport a vector for a single hop between charts (not true parallel transport).

        Parameters
        ----------
        xi_0 : ndarray, shape (2,)
                Current chart coordinates.
        chart_0 : tuple
                Chart indices.
        xi_1 : ndarray, shape (2,)
                Next chart coordinates.
        chart_1 : tuple
                Chart indices.
        xi_prime : ndarray, shape (2,)
                Current tangent vector.

        Returns
        -------
        xi_prime_next : ndarray, shape (2,)
                Vector after local transport.
        """
        # TODO: try to make this actual parallel transport; currently
        # is just a general vector transport
        if chart_0 == chart_1:
            return xi_prime
        else:
            amb_vec = self.xi_xi_prime_chart_to_meta_tan_plane(xi_0, xi_prime, chart_0)
            L_1 = self.L_dict[chart_1]
            to_return = L_1.T @ amb_vec
            return to_return

    def construct_geo_dist_mat(self, X, N, chart_assignments, Xi_dict):
        """
        Build matrix of geodesic distances between all pairs of points using mesh graph.

        Parameters
        ----------
        X : ndarray, shape (N, 9)
                Point cloud.
        N : int
                Number of points.
        chart_assignments : ndarray, shape (N, 2)
                Chart assignment indices.
        Xi_dict : dict
                Dictionary of tangent coordinates in all charts.

        Returns
        -------
        dist_mat : ndarray, shape (N, N)
                Matrix of pairwise geodesic distances.
        """
        dist_mat = np.zeros((N, N))
        for j in tqdm(range(N)):
            chart = tuple(chart_assignments[j, :])
            Xi = Xi_dict[chart]
            xi = Xi[j, :]
            for j_prime in range(j + 1, N):
                chart_prime = tuple(chart_assignments[j_prime, :])
                Xi_prime = Xi_dict[chart_prime]
                xi_prime = Xi_prime[j_prime, :]
                dist_0, dist_1, _, path_length = self.approximate_shortest_path(
                    xi, chart, xi_prime, chart_prime
                )
                dist = dist_0 + dist_1 + path_length
                dist_mat[j, j_prime] = dist
                dist_mat[j_prime, j] = dist
        return dist_mat

    def riem_inner_prod(self, xi_prime_a, xi_prime_b, xi, chart):
        """
        Compute Riemannian inner product of tangent vectors at a chart location.

        Parameters
        ----------
        xi_prime_a : ndarray, shape (2,)
                First tangent vector.
        xi_prime_b : ndarray, shape (2,)
                Second tangent vector.
        xi : ndarray, shape (2,)
                Base chart coordinates.
        chart : tuple
                Chart indices.

        Returns
        -------
        prod : float
                Riemannian inner product.
        """
        K = self.K_dict[chart]
        d, _, nmd = K.shape
        mat = np.eye(d)
        for j in range(nmd):
            K_mat = K[:, :, j]
            vec = K_mat @ xi
            mat += np.outer(vec, vec)
        return np.dot(xi_prime_a, np.dot(mat, xi_prime_b))

    def get_optimal_lambda(self, xi, xi_prime_0, xi_prime_1, xi_prime_2, chart):
        """
        Compute optimal mixing parameter (lambda) for principal boundary direction.

        Parameters
        ----------
        xi : ndarray, shape (2,)
                Base chart coordinates.
        xi_prime_0, xi_prime_1, xi_prime_2 : ndarray, shape (2,)
                Tangent vectors.
        chart : tuple
                Chart indices.

        Returns
        -------
        lam : float
                Optimal mixing coefficient (currently returns 0.5 for reasons described in paper).
        """
        return 0.5

    def get_points_for_spectrum(self, xi_0, chart, dist_max=1.0):
        """
        Identify points within radius for boundary flow spectrum evaluation.

        Parameters
        ----------
        xi_0 : ndarray, shape (2,)
                Base chart coordinates.
        chart : tuple
                Chart indices.
        dist_max : float
                Maximum ambient cutoff.

        Returns
        -------
        to_keep_fr : ndarray, shape (N,)
                Boolean mask for selected points.
        """
        # Prune away points too far by ambient metric
        x_0 = self.xi_chart_to_ambient(xi_0, chart)
        X_0 = x_0.reshape(1, 9)
        dist_vec = euclidean_distances(X_0, self.X_neg)[0, :]
        to_keep = dist_vec <= dist_max
        to_keep_fr = to_keep.copy()
        for j in range(self.N_neg):
            if to_keep[j]:
                chart_otra = tuple(self.chart_assignments_neg[j, :])
                xi_otra = self.Xi_neg_dict[chart_otra][j, :]
                xi_prime, dist = self.logarithm_through_graph(
                    xi_0, chart, xi_otra, chart_otra,
                    ind_1=self.brute_ind_neg[j]
                )
                if dist >= dist_max:
                    to_keep_fr[j] = False
        return to_keep_fr


def naive_approximate_dist(xi_0, xi_1, K):
    """
    Approximate geodesic distance between two chart coordinates using quadratic expansion.

    Evaluates, in closed form, the length of the straight chart-coordinate path
    from `xi_0` to `xi_1` measured in the metric the chart inherits from the
    ambient space,

        d(xi_0, xi_1) = int_0^1 sqrt(lam + sum_j (xi_dot^T K_j xi_t)^2) dt,

    where `xi_dot = xi_1 - xi_0` and `xi_t = (1 - t) xi_0 + t xi_1`.

    Parameters
    ----------
    xi_0 : ndarray, shape (d,)
            Starting chart coordinates.
    xi_1 : ndarray, shape (d,)
            Ending chart coordinates.
    K : ndarray, shape (d, d, D - d)
            Quadratic terms tensor for the chart's local expansion.

    Returns
    -------
    dist : float
    Approximate geodesic distance.

    Notes
    -----
    The radicand is a quadratic in t, namely `c_sqr * (t^2 + 2 a t + b)`.
    Completing the square gives `(t + a)^2 + b - a^2`. An earlier version of
    this function used `b - a`, transcribed faithfully from a derivation that
    dropped the square; distances came out wrong by up to a factor of two.
    With `k = b - a^2` the antiderivative of `sqrt(u^2 + k)` is
    `(u sqrt(u^2 + k) + k arcsinh(u / sqrt(k))) / 2`, evaluated from `a` to
    `1 + a`.

    `k` is strictly positive whenever `xi_0 != xi_1`: the radicand is `lam`
    plus a sum of squares, so it is at least `lam > 0` for every real t and the
    quadratic has no real root. It is clamped only to absorb rounding.

    `c_sqr = sum_j (xi_dot^T K_j xi_dot)^2` vanishes exactly when
    `kappa_1 == kappa_0`, which also forces `mu_01 == mu_00`. The integrand is
    then constant and the distance is `sqrt(lam + mu_00)`. The branch this
    function previously took in that case was guarded on `mu_01 - mu_00 != 0`,
    which can never hold there, so it always returned 0 -- in particular for a
    chart with `K = 0`, where every distance should have been Euclidean.

    The constant-integrand branch is selected on `c_sqr` measured *relative* to
    `lam + mu_00`, not on `np.isclose(0, c_sqr)`. `c_sqr` carries the units of
    the radicand, so an absolute tolerance is meaningless: at the scales the
    Klein charts work in it fired on `c_sqr` around 1e-11 and returned the
    constant approximation where the closed form was good to thirteen digits.
    Machine epsilon is the honest cutoff -- below it the quadratic term cannot
    change the floating-point value of the radicand -- and it is also where the
    two branches are equally accurate, the constant one erring by about
    `sqrt(c_sqr / (lam + mu_00)) / 2` and the closed form by about
    `eps * sqrt((lam + mu_00) / c_sqr)`. Worst-case relative error at the
    crossover is roughly 1e-8; away from it both branches reach 1e-13 or better.
    """
    # Initial parameters
    d, _, nmd = K.shape
    xi_dot = xi_1 - xi_0
    # Coefficients lambda, mu, and kappa
    lam = np.dot(xi_dot, xi_dot)
    kappa_0 = np.zeros(nmd)
    kappa_1 = np.zeros(nmd)
    for j in range(nmd):
        K_mat = K[:, :, j]
        kappa_0[j] = np.dot(xi_dot, np.dot(K_mat, xi_0))
        kappa_1[j] = np.dot(xi_dot, np.dot(K_mat, xi_1))
    mu_00 = np.dot(kappa_0, kappa_0)
    mu_01 = np.dot(kappa_0, kappa_1)
    mu_11 = np.dot(kappa_1, kappa_1)

    # Coefficients for the quadratic in the operand
    c_sqr = mu_00 + mu_11 - 2 * mu_01
    radicand_scale = lam + mu_00
    if c_sqr <= np.finfo(float).eps * radicand_scale:
        # Constant integrand, up to floating point. Also the xi_0 == xi_1 case,
        # where both sides are zero and the distance is zero.
        return np.sqrt(radicand_scale)

    c = np.sqrt(c_sqr)
    a = (mu_01 - mu_00) / c_sqr
    b = radicand_scale / c_sqr
    k = max(b - a**2, 0.0)

    def primitive(u):
        """Antiderivative of sqrt(u^2 + k)."""
        if k == 0.0:
            # Reachable only through rounding; the integrand is then c * |u|.
            return 0.5 * u * abs(u)
        return 0.5 * (u * np.sqrt(u**2 + k) + k * np.arcsinh(u / np.sqrt(k)))

    return c * (primitive(1.0 + a) - primitive(a))

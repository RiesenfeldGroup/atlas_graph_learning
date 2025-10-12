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
atan2 = np.arctan(2)
# Directory for loading precomputed terms (mostly for local
# quadratic fits
data_dir = "data/klein_synthetic"


def k_from_theta_phi(theta, phi):
    """Return the polynomial representing (theta, phi)
    according to the K9 representation of the Klein
    bottle."""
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
    """Evaluates the K9 polynomial of a (theta, phi)-
    tuple at the points in vals"""
    patch = np.zeros((3, 3))
    for jx, x in enumerate(vals):
        for jy, y in enumerate(vals):
            patch[jx, jy] = k(x, y)
    return patch.reshape(9)


def kernel(x):
    """Guassian kernel"""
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


class klein_atlas:
    """This is the class whose attributes and methods are
    used for both the integration of the Yao ODEs and the
    implementation of Yao's principal Riemannian boundary
    (PRB) algorithm"""

    def __init__(
        self, X_pos, X_neg, dist=1.0, kernel_fun=kernel
    ):
        """
        X_pos: NumPy array of shape (N, 9) whose rows
                correspond to points from the positive
                class (it is assumed that X_pos and X_neg
                are of the same shape)
        X_neg: NumPy array of shape (N, 9) whose rows
                correspond to points from the negative
                class (it is assumed that X_pos and X_neg
                are of the same shape)
        dist: distance used for cutoff in computing local
                covariance matrix
        kernel_fun: callable used for the kernel function in
                Section 2.2 of Yao and Zhang
        """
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

        # Set up attributes respective of data
        print("Setting up attributes respective of data.")
        self.X_pos = X_pos
        self.X_neg = X_neg
        self.N_pos = X_pos.shape[0]
        self.N_neg = X_neg.shape[0]
        self.X = np.vstack([self.X_pos, self.X_neg])
        self.N = self.X.shape[0]
        self.chart_assignments_pos = self.assign_charts(self.X_pos)
        self.chart_assignments_neg = self.assign_charts(self.X_neg)

        ### Dicts of coordinate chart representations
        self.Xi_pos_dict = {}
        self.Xi_neg_dict = {}
        for j_theta, theta in enumerate(self.thetas):
            for j_phi, phi in enumerate(self.phis):
                key = (j_theta, j_phi)
                center = self.center_dict[key]
                L = self.L_dict[key]
                self.Xi_pos_dict[key] = (self.X_pos - center) @ L
                self.Xi_neg_dict[key] = (self.X_neg - center) @ L

        ### Cache quadratic terms
        self.T_pos_dict = {}
        self.T_neg_dict = {}
        for j_theta, theta in enumerate(self.thetas):
            for j_phi, theta in enumerate(self.phis):
                key = (j_theta, j_phi)
                Xi_pos = self.Xi_pos_dict[key]
                Xi_neg = self.Xi_neg_dict[key]
                self.T_pos_dict[key] = get_quadratic_and_const_terms(Xi_pos)
                self.T_neg_dict[key] = get_quadratic_and_const_terms(Xi_neg)

        # Create overlap graph of charts (not necessary for PRB
        # implementation)
        ### Populate nodes and node labels
        self.chart_graph = nx.Graph()
        for j_theta in range(self.n_flags):
            for j_phi in range(self.n_flags):
                node = (j_theta, j_phi)
                self.chart_graph.add_node(node)

        ### Populate edges and edge weights
        for j_theta in range(self.n_flags):
            for j_phi in range(self.n_flags):
                node_1 = (j_theta, j_phi)
                center_1 = self.center_dict[node_1]
                rad_1 = self.rad_dict[node_1]
                L_1 = self.L_dict[node_1]
                for j_theta_prime in range(self.n_flags):
                    for j_phi_prime in range(self.n_flags):
                        node_2 = (j_theta_prime, j_phi_prime)
                        if node_1 != node_2:
                            center_2 = self.center_dict[node_2]
                            rad_2 = self.rad_dict[node_2]
                            L_2 = self.L_dict[node_2]
                            if overlap_oracle(center_1, center_2, rad_1, rad_2):
                                weight = weight_fun(L_1, L_2)
                                self.chart_graph.add_edge(node_1, node_2, weight=weight)
        # Create enormous graph that comprises a fine mesh of the union
        # of the images of the coordinate charts
        print("Constructing enormous graph for brute-force geodesic approximation.")
        cond = False
        eps = 0.6
        while not cond:
            print("Trying eps = " + str(eps))
            self.X_brute, self.G_brute = self.construct_enormous_graph(eps=eps)
            if nx.is_connected(self.G_brute):
                cond = True
            eps += 0.1
        self.chart_assignments_brute = self.assign_charts(self.X_brute)
        self.Xi_brute_dict = {}
        for j_theta in range(self.n_flags):
            for j_phi in range(self.n_flags):
                chart = (j_theta, j_phi)
                L = self.L_dict[chart]
                center = self.center_dict[chart]
                self.Xi_brute_dict[chart] = (self.X_brute - center) @ L

        # Creating cache of shortest paths
        self.shortest_path_cache = {}

    def assign_charts(self, X):
        """X is a NumPy array of shape (N, 9).
        returns a NumPy array of shape (N, 2);
        each row encodes a 2-tuple denoting
        a coordinate chart"""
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
        """Compute Riemannian logarithms based at xi_0 of all positive
        points within (naive-approximate) distance of dist_max of xi_0,
        and returns weighted covariance matrix of these logarithms, as
        well as weighted mean.

        xi_0: NumPy array of shape (2,); tangential coordinates
        chart: 2-tuple of ints used to represent coordinate chart
        dist_max: largest distance for which to allow a point to
                              be considered in covariance computation

        Returns:
        V: NumPy array of shape (2, 2); weighted covariance matrix
                of Riemannian logarithms
        (unnamed): NumPy array of shape (2,); average Riemannian
                logarithm"""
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
                    xi_0, chart, xi_otra, chart_otra
                )
                if dist <= dist_max:
                    kern_coeff = self.kernel(dist)
                    xi_prime_list.append(kern_coeff * xi_prime)
        Xi_prime = np.vstack(xi_prime_list)
        cov_mat = np.cov(Xi_prime, rowvar=False)
        _, V = np.linalg.eigh(cov_mat)

        return V, np.mean(Xi_prime, axis=0)

    def evaluate_neg_flow_spectrum(self, xi_0, chart, dist_max=1.0):
        """Compute Riemannian logarithms based at xi_0 of all negative
        points within (naive-approximate) distance of dist_max of xi_0,
        and returns weighted covariance matrix of these logarithms, as
        well as weighted mean.

        xi_0: NumPy array of shape (2,); tangential coordinates
        chart: 2-tuple of ints used to represent coordinate chart
        dist_max: largest distance for which to allow a point to
                              be considered in covariance computation

        Returns:
        V: NumPy array of shape (2, 2); weighted covariance matrix
                of Riemannian logarithms
        (unnamed): NumPy array of shape (2,); average Riemannian
                logarithm"""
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
                    xi_0, chart, xi_otra, chart_otra
                )
                if dist <= dist_max:
                    kern_coeff = self.kernel(dist)
                    xi_prime_list.append(kern_coeff * xi_prime)
        Xi_prime = np.vstack(xi_prime_list)
        cov_mat = np.cov(Xi_prime, rowvar=False)
        _, V = np.linalg.eigh(cov_mat)

        return V, np.mean(Xi_prime, axis=0)

    def construct_boundary_fun(self, rad, h_vec, H):
        """Construct a boundary function: a quartic
        polynomial in tangential coordinates that is
        negative when a point belongs to the chart and
        is positive otherwise. Quartic is described in
        project writeup.

        rad (float): radius of the ball in tangential
                coordinates
        h_vec: parameter from local quadratic approximation
        H: parameter from local quadratic approximation"""
        HtH = H @ H.T
        hth = np.dot(h_vec, h_vec)
        Hth = H @ h_vec
        Hth2 = 2 * Hth
        rad_sqr = rad**2
        c = hth - rad_sqr

        def boundary_fun(tau):
            tau_quad = get_quadratic_terms(tau)
            quart = np.dot(tau_quad, np.dot(HtH, tau_quad))
            quad = np.dot(tau, tau)
            quad_long = 2 * np.dot(Hth2, tau_quad)
            return quart + quad + quad_long + c

        return boundary_fun

    def principal_flow_pos_mod_iter(
        self, xi, chart, stepsize, amb_prev=None, dist_max=1.0
    ):
        """Single Euler iteration.

        xi: NumPy array of shape (2,); tangential coordinates of
                current iterate
        chart: 2-tuple of ints, denoting chart of current iterate
        stepsize (float): size of stepsize for Euler iteration
        amb_prev: ambient representation of tangent vector of
                previous iterate. If amb_prev is None, then no
                information of the previous iterate is used to
                maintain direction. Otherwise, this is a NumPy
                array of shape (9,)
        dist_max (float); largest distance for which to allow a
                point to be considered in covariance computation

        Returns:
        xi: NumPy array of shape (2,); tangential coordinates of
                new iterate
        chart: 2-tuple of ints; chart of new iterate"""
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
        """Single Euler iteration.

        xi: NumPy array of shape (2,); tangential coordinates of
                current iterate
        chart: 2-tuple of ints, denoting chart of current iterate
        stepsize (float): size of stepsize for Euler iteration
        amb_prev: ambient representation of tangent vector of
                previous iterate. If amb_prev is None, then no
                information of the previous iterate is used to
                maintain direction. Otherwise, this is a NumPy
                array of shape (9,)
        dist_max (float); largest distance for which to allow a
                point to be considered in covariance computation

        Returns:
        xi: NumPy array of shape (2,); tangential coordinates of
                new iterate
        chart: 2-tuple of ints; chart of new iterate"""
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
        """Takes coordinate-chart representation of point
        on atlas-graph representation of manifold to ambient
        space (see Sritharan et al.)"""
        L = self.L_dict[chart]
        M = self.M_dict[chart]
        center = self.center_dict[chart]
        h_mat = self.h_mat_dict[chart]
        xi_quad = get_quadratic_and_const_terms(xi)
        quad_term = M @ h_mat.T @ xi_quad
        lin_term = L @ xi
        return quad_term + lin_term + center

    def xi_chart_to_L_meta(self, xi, chart):
        """Compute tangent plane in ambient space at a
        point of the atlas-graph with respect to the local
        quadratic approximation. See project writeup."""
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
        """Takes point in coordinate chart of atlas-graph, together
        with tangent vector at that point, and returns the
        representation of the tangent vector in ambient space with
        respect to the local quadratic approximation."""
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

    def construct_enormous_graph(self, delta=0.1, eps=0.1):
        """Construct fine mesh of the K9 parametrization of
        the Klein bottle. Edge weights determined by ambient
        distance. This graph is used to compute graph
        shortest-paths between points, which are used as a
        proxy for geodesic paths and path-lengths."""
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
        X = x.reshape(1, 9)
        dists = euclidean_distances(X, self.X_brute)[0, :]
        return np.argmin(dists)

    def shortest_path_cached(self, ind_0, ind_1):
        """Return shortest path as list of nodes; memoized
        to improve performance."""
        key = (ind_0, ind_1)
        try:
            return self.shortest_path_cache[key]
        except KeyError:
            path = nx.shortest_path(
                self.G_brute, weight="weight", source=ind_0, target=ind_1
            )
            path_len = nx.shortest_path_length(
                self.G_brute, weight="weight", source=ind_0, target=ind_1
            )
            value = (path, path_len)
            self.shortest_path_cache[key] = value
            return value

    def approximate_shortest_path(self, xi_0, chart_0, xi_1, chart_1):
        """Graph-shortest-path between two points in the atlas-graph."""
        x_0 = self.xi_chart_to_ambient(xi_0, chart_0)
        x_1 = self.xi_chart_to_ambient(xi_1, chart_1)
        ind_0 = self.find_closest_brute_point(x_0)
        ind_1 = self.find_closest_brute_point(x_1)
        x_prime_0 = self.X_brute[ind_0, :]
        x_prime_1 = self.X_brute[ind_1, :]
        dist_0 = np.linalg.norm(x_0 - x_prime_0)
        dist_1 = np.linalg.norm(x_1 - x_prime_1)
        path_pre, path_len = self.shortest_path_cached(ind_0, ind_1)
        path = path_pre.copy()
        return dist_0, dist_1, path, path_len

    def approximate_frechet_mean(self, xi_0, chart_0, xi_1, chart_1):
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

    def logarithm_through_graph(self, xi_0, chart_0, xi_1, chart_1, show=False):
        dist_0, dist_1, path, path_length = self.approximate_shortest_path(
            xi_0, chart_0, xi_1, chart_1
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
        a11 = self.riem_inner_prod(xi_prime_1, xi_prime_1,
                        xi, chart)
        a12 = self.riem_inner_prod(xi_prime_1, xi_prime_2,
                        xi, chart)
        a22 = self.riem_inner_prod(xi_prime_2, xi_prime_2,
                        xi, chart)
        diff = xi_prime_1 - xi_prime_2
        eta = self.riem_inner_prod(xi_prime_0, diff, xi, chart)
        lam = (eta + a22 - a12) / (a11 + a22 - 2*a12)
        print(lam)
        """
        return 0.5

    def get_points_for_spectrum(self, xi_0, chart, dist_max=1.0):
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
                    xi_0, chart, xi_otra, chart_otra
                )
                if dist >= dist_max:
                    to_keep_fr[j] = False
        return to_keep_fr


def weight_fun(L_1, L_2):
    inner = L_1.T @ L_2
    Lam_sqr, _ = np.linalg.eigh(inner @ inner.T)
    Lam = np.sqrt(Lam_sqr)
    arccos = np.arccos(Lam)
    return np.dot(arccos, arccos)


def overlap_oracle(p_1, p_2, r_1, r_2):
    norm_dif = np.linalg.norm(p_2 - p_1)
    quad_term = (norm_dif - r_1) ** 2
    return (quad_term - r_2**2) < 0


def naive_approximate_dist(xi_0, xi_1, K):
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
    ### Experimental coefficients
    ### End experimental coefficients
    c_sqr = mu_00 + mu_11 - 2 * mu_01
    if not np.isclose(0, c_sqr):
        c = np.sqrt(c_sqr)
        A = mu_01 - mu_00
        B = lam + mu_00
        a = A / c_sqr
        # Compute summand of solved integral
        Aa = A * a
        summand_a = (1 + a) / 2 * np.sqrt(c_sqr + A + Aa + B)
        summand_b = -a / 2 * np.sqrt(Aa - A + B)
        summand_c = (
            (B - A)
            / (2 * c)
            * np.log(c_sqr + A + np.sqrt((c_sqr + A) ** 2 + c_sqr * (B - A)))
        )
        summand_d = (A - B) / (2 * c) * np.log(A + np.sqrt(A**2 + c_sqr * (B - A)))
        summed = summand_a + summand_b + (summand_c + summand_d)
        return summed
    else:
        denom = 3 * (mu_01 - mu_00)
        if not np.isclose(0, denom):
            summand_a = (lam + 2 * mu_01 - mu_00) ** 1.5
            summand_b = -((lam + mu_00) ** 1.5)
            return (summand_a + summand_b) / denom
        else:
            return 0.0

    def get_points_for_spectrum(self, xi_0, chart, dist_max=1.0):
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
                    xi_0, chart, xi_otra, chart_otra
                )
                if dist >= dist_max:
                    to_keep_fr[j] = False
        return to_keep_fr


def theta_phi_grad_from_sympy(theta, phi):
    df_dt = k9_t_fun(theta, phi).reshape(9)
    df_dp = k9_p_fun(theta, phi).reshape(9)
    return np.vstack([df_dt, df_dp])


def find_closest_theta_phi(x, n_iters=1000, eps=1e-8, alpha=0.1, theta_0=0, phi_0=0):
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
    X = x.reshape(1, 9)
    dist_vec = euclidean_distances(X, k9_pts)[0, :]
    ind = np.argmin(dist_vec)
    theta, phi = theta_phi[ind, :]
    return theta, phi


def get_jacobian(theta, phi):
    grad_t = k9_t_fun(theta, phi).reshape(9)
    grad_p = k9_p_fun(theta, phi).reshape(9)
    grad = np.vstack([grad_t, grad_p]).T
    return grad

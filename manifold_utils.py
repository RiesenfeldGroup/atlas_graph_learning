from collections import OrderedDict

import numpy as np
import jax.numpy as jnp
from pymanopt import Problem
from pymanopt.function import jax as fjax
import pymanopt.manifolds as mflds
from pymanopt.optimizers import SteepestDescent
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import euclidean_distances

cached_triu_indices = {}

def memoized_triu_indices(d):
    """
    Accesses the precomputed indices if cached;
    otherwise calls np.triu_indices(d) and caches
    within cached_triu_indices
    """
    try:
        return cached_triu_indices[d]
    except KeyError:
        inds = np.triu_indices(d)
        cached_triu_indices[d] = inds
        return inds

def get_quadratic_terms(x_mat):
    """
    If x_mat is a NumPy array of shape (n, d), each of whose
    rows are vectors of length d with values x_i,
    this function returns a matrix of all terms x_i*x_j
    for i <= j per row. The ordering of these products is inherited
    from np.triu_indices.
    """
    rows = []
    if len(x_mat.shape) == 2:
        N, d = x_mat.shape
        triu_inds = memoized_triu_indices(d)
        for j in range(N):
            vec = x_mat[j, :]
            rows.append(np.outer(vec, vec)[triu_inds])
        return np.vstack(rows)
    elif len(x_mat.shape) == 1:
        d = len(x_mat)
        triu_inds = memoized_triu_indices(d)
        return np.outer(x_mat, x_mat)[triu_inds]
    else:
        raise ValueError("x_mat should be a 1d or 2d array; instead, has shape "+str(x_mat.shape))

def get_quadratic_and_const_terms(x_mat):
    if len(x_mat.shape) == 2:
        N, d = x_mat.shape
        return np.hstack([np.ones((N, 1)), get_quadratic_terms(x_mat)])
    elif len(x_mat.shape) == 1:
        d = len(x_mat)
        return np.hstack([1.0, get_quadratic_terms(x_mat)])
    else:
        raise ValueError("x_mat should be a 1d or 2d array; instead, has shape "+str(x_mat.shape))

def quad_fit_full(points, d, L=None, M=None):
    """
    inputs:
    points (np.ndarray): data matrix of shape n_points x dim_ambient
    d (int): suspected instrinsic dimension of the manifold

    outputs:
    TODO
    """
    # Get number of points and ambient dimension
    N, n = points.shape

    # Center points
    mean = np.mean(points, axis=0)
    X = points - mean

    # Compute top d principal components
    # Note that the ith column of U corresponds to the
    # ith entry of L
    # Note that the eigenvalues in L are given in
    # ascending order

    if L is None and M is None:
        # Get orthonormal bases for tangent plane
        # and normal plane
        pca = PCA()
        pca.fit(X)
        ## Tangent plane
        L = pca.components_[:d, :].T
        ## Normal plane
        M = pca.components_[d:, :].T

    # Project points onto tangent and normal planes
    X_par = X @ L
    X_perp = X @ M

    # For each point, compute values of constant and
    # quadratic terms
    t_mat = get_quadratic_and_const_terms(X_par)

    # Compute from Equations 11 in the supplementary material
    # of Sritharan et al. (2021)
    t_inner_inv = np.linalg.inv(t_mat.T @ t_mat)
    h_mat = t_inner_inv @ t_mat.T @ X_perp
    Sig_eps_pre = X_perp - t_mat @ h_mat
    Sig_eps = (Sig_eps_pre.T @ Sig_eps_pre) / N

    # Return computed values
    quad_params = {}
    quad_params["mean"] = mean
    quad_params["L"] = L
    quad_params["M"] = M
    quad_params["X_par"] = X_par
    quad_params["t_mat"] = t_mat
    quad_params["h_mat"] = h_mat
    quad_params["Sig_eps"] = Sig_eps

    return quad_params

def get_sig_eps_stats(Sig_eps):
    """
    Get statistics about variances of residuals
    """
    Sig_eps_diag = np.diag(Sig_eps)
    stats = {}
    stats["0.25 percentile"] = np.percentile(Sig_eps_diag, 25)
    stats["0.5 percentile"] = np.percentile(Sig_eps_diag, 50)
    stats["0.75 percentile"] = np.percentile(Sig_eps_diag, 75)
    stats["mean"] = np.mean(Sig_eps_diag)
    stats["max"] = np.max(Sig_eps_diag)

    return stats

def get_sig_h_stats(Sig_eps, t_mat):
    """
    Get statistics about variances of quadratic coefficients
    """
    t_inner_inv = np.linalg.inv(t_mat.T @ t_mat)
    Sig_h_diag = np.kron(np.diag(Sig_eps), np.diag(t_inner_inv))
    stats = {}
    stats["0.25 percentile"] = np.percentile(Sig_h_diag, 25)
    stats["0.5 percentile"] = np.percentile(Sig_h_diag, 50)
    stats["0.75 percentile"] = np.percentile(Sig_h_diag, 75)
    stats["mean"] = np.mean(Sig_h_diag)
    stats["max"] = np.max(Sig_h_diag)

    return stats

def h_mat_to_trilinear(h_mat):
    """
    h_mat as output from quad_fit_naive
    d is intrinsic dimension of manifold
    D is ambient dimension
    """
    # Trim constant terms
    h_mat_trimmed = h_mat[1:, :]
    d_tri, D = h_mat_trimmed.shape
    d = int((np.sqrt(1 + 8*d_tri) - 1) / 2)

    # Get upper-triangular indices
    row_inds, col_inds = memoized_triu_indices(d)

    # Initialize 3-tensor
    to_return = np.zeros((d, d, D), dtype=np.float64)

    # Iterate over codimensions
    for alpha in range(D):
        # Iterate over combinations of tangent dimensions
        for i, inds in enumerate(zip(row_inds, col_inds)):
            j, k  = inds
            if j == k:
                to_return[j, k, alpha] = h_mat_trimmed[i, alpha]
            else:
                to_return[j, k, alpha] = h_mat_trimmed[i, alpha] / 2
                to_return[k, j, alpha] = h_mat_trimmed[i, alpha] / 2
    return to_return

def eigendecomps_from_trilinear(H):
    d, _, D = H.shape
    eig_decomps = []
    for alpha in range(D):
        eig_decomps.append(np.linalg.eigh(H[:, :, alpha]))
    return eig_decomps

def lexsort_list_of_tuples(list_o_t):
    """
    Lexicographically sort a list of tuples of floats,
    using np.lexsort to implement the actual lexicographic
    sorting.
    """
    # Convert list of tuples to 2D NumPy array
    arr = np.vstack([np.array(toop) for toop in list_o_t])
    # Use NumPy's lexicographic sort
    sorted_inds = np.lexsort(arr.T)
    # Revert to list of tuples
    return [tuple(arr[ind, :]) for ind in sorted_inds]

def sample_from_d_sphere(n_points, d):
    # Generate angular coordinates
    ang_coors_pre = np.random.randn(n_points, d)
    norms = np.linalg.norm(ang_coors_pre, axis=1)
    inv_norms = 1/norms
    ang_coors = np.einsum("ij,i->ij", ang_coors_pre, inv_norms)

    return ang_coors

def sample_from_d_ball(n_points, d):
    # Generate angular coordinates
    ang_coors_pre = np.random.randn(n_points, d)
    norms = np.linalg.norm(ang_coors_pre, axis=1)
    inv_norms = 1/norms
    ang_coors = np.einsum("ij,i->ij", ang_coors_pre, inv_norms)

    # Generate radial coordinate
    radii_pre = np.random.rand(n_points)
    radii = radii_pre**(1/d)

    return np.einsum("ij,i->ij", ang_coors, radii)

def solve_shrinking_quadratic(x, cp, Sigma_p):
    x_norm_sqr = np.inner(x, Sigma_p @ x)
    cp_norm_sqr = np.inner(cp, Sigma_p @ cp)
    mixed = np.inner(x, Sigma_p @ cp)
    t = (mixed - np.sqrt(mixed**2 - x_norm_sqr*(cp_norm_sqr - 1))) / x_norm_sqr
    return t

def chakraborty_express(X, Y, t):
    """
    X and Y are N x d Stiefel matrices (i.e. their columns are
    orthonormal). This function computes the "thin" SVD of
    (1 - X@X.T)@Y@(X.T @ Y)^{-1}. It then uses this information
    to translate along a geodesic of the Grassmannian according
    to eqn 4 of Chakraborty et al. 2017

    For context, see between eqns 4 and 5 from Chakraborty et al.
    2017

    NOTE: It must be the case that X.T @ Y is invertible
    """
    # Get terms A and B of the matrix product A@Y@B in the
    # doctring
    N, d = X.shape    # X,Y should have same shape
    I = np.eye(N)    # N x N identity matrix
    A = I - (X @ X.T)
    B = np.linalg.inv(X.T @ Y)

    # Compute SVD of matrix product
    P = A @ Y @ B
    U, s, Vh = np.linalg.svd(P)

    # Compute matrix of angle arctangents
    Theta = np.diag(np.arctan(s))

    # Move length t along geodesic from X to Y on Grassmann
    cos_term = X @ Vh.T
    cos_term_complete = cos_term @ np.cos(Theta*t)
    sin_term_complete = U[:, :d] @ np.sin(Theta*t)
    new_mat = cos_term_complete + sin_term_complete

    # Perform Gram-Schmidt on columns of new_mat
    Q, _ = np.linalg.qr(new_mat)

    return Q

def iga(stiefel_list):
    """
    Performs IGA from Chakraborty et al. Each matrix in stiefel_list must
    be a Stiefel matrix, and all Stiefel matrices must have same shape.

    This method performs an online approximation of the Grassmann average
    using iterated calls to chakraborty_express
    """
    for j, Y in enumerate(stiefel_list):
        if j == 0:
            X = Y
        else:
            X = chakraborty_express(X, Y, (j+1)**(-1))
    return X

def arccos_catch_nan_scalar(scalar):
    """
    Implement numpy.arccos on a scalar value, except catch NaNs and
    convert to zero
    """
    temp = np.arccos(scalar)
    return 0 if np.isnan(temp) else temp

# Implement numpy.arccos on an array, except catch NaNs and convert
# to zero
arccos_catch_nan = np.vectorize(arccos_catch_nan_scalar)

# Exception to catch when LazyNeretinConvolution
# reaches all points
class NeretinEndError(Exception):
    pass

# Exception to catch when LazyNeretinConvolution
# is not doing anything statistically significant
class NeretinSmallError(Exception):
    pass

class LazyNeretinConvolution:
    def __init__(self, X, x_0, d,
            start, step, hwl):
        # Save attributes from args
        self.X = X
        self.N, self.D = self.X.shape
        self.x_0 = x_0
        self.d = d
        self.start = start
        self.step = step
        self.hwl = hwl

        # Sort points by pairwise distance from self.x_0
        X_0 = self.x_0.reshape(1, self.D)
        self.dist_vec = euclidean_distances(X_0, self.X)[0, :]
        self.inds = list(range(self.N))
        self.inds.sort(key=lambda x: self.dist_vec[x])

        # Create system for storing tangent approximations
        self.tan_apps = []
        self.n_pts = 0

        # Create system for storing pairwise Grassmann distances
        self.distances = {}

    def get_effective_index(self, ind):
        return self.start + ind*self.step

    def __getitem__(self, ind):
        if ind < self.n_pts:
            return self.tan_apps[ind]
        elif ind == self.n_pts:
            # Compute effective index
            ind_eff = self.get_effective_index(ind)
            if ind_eff >= self.N:
                raise NeretinEndError("ind_eff has exceeded number of points.")

            # Look at points with index up to ind_eff
            X_prime = self.X[self.inds[:ind_eff], :]
            cov_mat = np.cov(X_prime, rowvar=False)
            _, V = np.linalg.eigh(cov_mat)
            tan_app = V[:, -self.d:]
            self.tan_apps.append(tan_app)
            self.n_pts += 1
            return tan_app
        else:
            raise KeyError("ind must be less than or equal to self.n_pts. The input value of ind was "+str(ind)+"; the value of self.n_pts was "+str(self.n_pts)+".")

    def clear(self):
        self.tan_apps = []
        self.distances.clear()
        self.n_pts = 0

    def get_Grassmann_dist(self, ind_j, ind_k):
        if (ind_j > ind_k):
            assert ValueError("ind_j must be less than or equal to ind_k.")
        elif (ind_j == ind_k):
            self.distances[(ind_j, ind_k)] = 0.0
            return 0.0
        else:
            try:
                return self.distances[(ind_j, ind_k)]
            except KeyError:
                L_j = self[ind_j]
                L_k = self[ind_k]
                Lambda, _ = np.linalg.eig(L_j.T @ L_k)
                dist = np.sum(np.arccos(Lambda)**2)
                self.distances[(ind_j, ind_k)] = dist
                return dist

    def convolution_til_bust(self):
        two_hwl_p1 = 2*self.hwl + 1
        cond_outer = True
        n_std = 1.0
        while cond_outer:
            ind = self.hwl
            for j in range(ind + 1):
                self[j]
            old_mean = np.nan
            old_std = np.nan
            cond = True
            while cond:
                try:
                    dists = []
                    for j in range(ind - self.hwl, ind + self.hwl + 1):
                        if j <= ind:
                            lesser = j
                            greater = ind
                        else:
                            lesser = ind
                            greater = j
                        dists.append(self.get_Grassmann_dist(lesser, greater))
                    moving_mean = np.mean(dists)
                    moving_std = np.std(dists)
                    if not np.isnan(old_mean):
                        if moving_mean >= old_mean + n_std*old_std:
                            cond = False
                            cond_outer = False
                    old_mean = moving_mean
                    old_std = moving_std
                    ind += 1
                except NeretinEndError:
                    self.clear()
                    n_std *= 0.5
                    cond = False
        if n_std < 0.1:
            raise NeretinSmallError("Shrunk to too few standard deviations.")
        return ind

def rooted_tan_plane_conformity(L, L_prime, p, p_prime):
    W = L.T @ L_prime
    Lambda_sqr, _ = np.linalg.eigh(W @ W.T)
    Lambda = np.sqrt(Lambda_sqr)
    # Trim entries of Lambda to 1.0 or below to avoid
    # error in the arccos call
    for j, val in enumerate(Lambda):
        if val > 1.0:
            Lambda[j] = 1.0
    grass_dist = np.sum(np.arccos(Lambda)**2)
    dist_vec = p - p_prime
    unit_dist_vec = dist_vec/np.linalg.norm(dist_vec)
    membership = np.sqrt(np.sum((L.T @ unit_dist_vec)**2))
    membership_prime = np.sqrt(np.sum((L_prime.T @ unit_dist_vec)**2))

    conformity = {}
    conformity["grass_dist"] = grass_dist
    conformity["membership"] = membership
    conformity["membership_prime"] = membership_prime
    return conformity

class AtlasGraph:
    def __init__(self, X: np.ndarray, nbhds: OrderedDict):
        """
        X : NumPy array of shape (n_pts, d_ambient) of data observations
        nbhds: OrderedDict instance with keys 0, .., (n_nbhds-1) that
                identifies to which chart each point belongs (a priori;
                the AtlasGraph class may effectively assign the point
                to a different chart). That is, the items of nbhds should
                be integers in the range 1, ..., (n_pts-1)
        """
        self.X = X.copy()
        self.n_pts, self.d_amb = self.X.shape
        self.nbhds = nbhds

    def identify_transition_boundaries(self, max_time=np.inf, max_iterations=np.inf,
                                                max_cost_evaluations=np.inf):
        """
        For each neighborhood, find the ellipsoid in ambient coordinates
        which best discriminates between points of the neighborhood and
        points of other neighborhoods
        """
        ### Look at product manifold of symmetric, positive-definite
        ### matrices of shape (d_amb, d_amb) and R^d_amb
#        mfld = mflds.Product([mflds.SymmetricPositiveDefinite(self.d_amb),
#                                mflds.Euclidean(self.d_amb)])
        mfld = mflds.SymmetricPositiveDefinite(self.d_amb)
        I_amb = np.eye(self.d_amb)
        for chart_ind, pt_ind_list in self.nbhds.items():
            # Keep track of points belonging to the chart of interest,
            # versus those belonging to other charts
            belongs_nbhd = np.zeros(self.n_pts, dtype=int)
            for pt_ind in pt_ind_list:
                belongs_nbhd[pt_ind] = 1
            X_nbhd = self.X[belongs_nbhd, :]
            # Find optimal discriminatory ellipsoid and centerpoint
            ### Perform optimization
            @fjax(mfld)
            def cost(A):
                # TODO: finish this
                pass
            problem = Problem(cost, A_0)
            optimizer = SteepestDescent(max_time=max_time,
                                        max_iterations=max_iterations,
                                        max_cost_evaluations=max_cost_evaluations)
            A = optimizer.run()


class RATSNeighborhoods:


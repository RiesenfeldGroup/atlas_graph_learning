import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from scipy.linalg import sqrtm

cached_triu_indices = {}


def memoized_triu_indices(d):
    """
    Return the indices for the upper triangle of a d x d matrix, caching for efficiency.

    Parameters
    ----------
    d : int
            The dimension of the square matrix.

    Returns
    -------
    inds : tuple of np.ndarray
            Two arrays representing the row and column indices for the upper triangle of a d x d matrix, including the diagonal.
    """
    try:
        return cached_triu_indices[d]
    except KeyError:
        inds = np.triu_indices(d)
        cached_triu_indices[d] = inds
        return inds


def get_quadratic_terms(x_mat):
    """
    Compute all quadratic terms x_i * x_j for each row of the input matrix (for i <= j).

    Parameters
    ----------
    x_mat : np.ndarray
            1D or 2D array. If 2D, shape (n, d), where each row is a d-dimensional vector.
            If 1D, a single d-dimensional vector.

    Returns
    -------
    np.ndarray
            For 2D input: shape (n, num_unique_terms), each row contains all unique quadratic terms for that sample.
            For 1D input: shape (num_unique_terms,), all unique quadratic terms for the vector.

    Raises
    ------
    ValueError
            If x_mat is not 1D or 2D.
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
        raise ValueError(
            "x_mat should be a 1d or 2d array; instead, has shape " + str(x_mat.shape)
        )


def get_quadratic_and_const_terms(x_mat):
    """
    Add a leading constant term to the quadratic terms output by get_quadratic_terms.

    Parameters
    ----------
    x_mat : np.ndarray
            1D or 2D input array as described for get_quadratic_terms.

    Returns
    -------
    np.ndarray
            For 2D: shape (n, 1 + num_unique_terms).
            For 1D: shape (1 + num_unique_terms,).
    """
    if len(x_mat.shape) == 2:
        N, d = x_mat.shape
        return np.hstack([np.ones((N, 1)), get_quadratic_terms(x_mat)])
    elif len(x_mat.shape) == 1:
        return np.hstack([1.0, get_quadratic_terms(x_mat)])
    else:
        raise ValueError(
            "x_mat should be a 1d or 2d array; instead, has shape " + str(x_mat.shape)
        )


def quad_fit_full(points, d, L=None, M=None):
    """
    Fit a full quadratic model, using tangent and normal planes.

    Parameters
    ----------
    points : np.ndarray
            Data matrix of shape (n_points, dim_ambient).
    d : int
            Suspected intrinsic dimension.
    L : np.ndarray, optional
            Tangent plane basis; if None, PCA-derived.
    M : np.ndarray, optional
            Normal plane basis; if None, PCA-derived.

    Returns
    -------
    quad_params : dict
            Dictionary with keys: ["mean", "L", "M", "X_par", "t_mat", "h_mat", "Sig_eps"]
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
        if pca.components_.shape[0] == n:
            M = pca.components_[d:, :].T
        else:
            proj_mat = np.eye(n) - L @ L.T
            M_pre = proj_mat @ np.random.randn(n, n - d)
            M, _ = np.linalg.qr(M_pre)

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


def h_mat_to_trilinear(h_mat):
    """
    Convert matrix of quadratic coefficients (from quad_fit_naive) into a trilinear 3-tensor.

    Parameters
    ----------
    h_mat : np.ndarray
            Matrix of coefficients, with leading constant term per column.

    Returns
    -------
    tensor : np.ndarray
            Trilinear tensor of shape (d, d, D).
    """
    # Trim constant terms
    h_mat_trimmed = h_mat[1:, :]
    d_tri, D = h_mat_trimmed.shape
    d = int((np.sqrt(1 + 8 * d_tri) - 1) / 2)

    # Get upper-triangular indices
    row_inds, col_inds = memoized_triu_indices(d)

    # Initialize 3-tensor
    to_return = np.zeros((d, d, D), dtype=np.float64)

    # Iterate over codimensions
    for alpha in range(D):
        # Iterate over combinations of tangent dimensions
        for i, inds in enumerate(zip(row_inds, col_inds)):
            j, k = inds
            if j == k:
                to_return[j, k, alpha] = h_mat_trimmed[i, alpha]
            else:
                to_return[j, k, alpha] = h_mat_trimmed[i, alpha] / 2
                to_return[k, j, alpha] = h_mat_trimmed[i, alpha] / 2
    return to_return


def curvatures_from_trilinear(H):
    """
    Compute eigen-decompositions for the slices along the ambient dimensions.

    Parameters
    ----------
    H : np.ndarray
            Tensor of shape (d, d, D).

    Returns
    -------
    eig_decomps : list of tuples
            List of eigenvalues/eigenvectors per ambient dimension.
    """
    d, _, D = H.shape
    eig_decomps = []
    for alpha in range(D):
        eig_decomps.append(np.linalg.eigh(H[:, :, alpha]))
    return eig_decomps


def vector_to_quad_vector(vec):
    """
    Create a vector of the form [x_1, ..., x_d, x_1^2, x_1 x_2, ..., x_d^2] from original vector.

    Parameters
    ----------
    vec : np.ndarray
            Input vector of shape (d,).

    Returns
    -------
    np.ndarray
            Output vector with linear and quadratic terms.
    """
    d = len(vec)
    quad_list = vec.tolist()
    for j in range(d):
        v_j = vec[j]
        for k in range(j, d):
            v_k = vec[k]
            quad_list.append(v_j * v_k)

    return np.array(quad_list)


def matrix_to_quad_vector_matrix(X):
    """
    Apply vector_to_quad_vector row-wise to a matrix.

    Parameters
    ----------
    X : np.ndarray
            Input matrix of shape (n, d).

    Returns
    -------
    np.ndarray
            Output matrix of shape (n, d + num_quad_terms).
    """
    n, d = X.shape
    quad_matrix_pre = []
    for j in range(n):
        x_j = X[j, :]
        quad_vec = vector_to_quad_vector(x_j)
        quad_matrix_pre.append(quad_vec)

    return np.vstack(quad_matrix_pre)


def quad_covector_to_covector_and_inner(quad_covector, d):
    """
    Split a quadratic covector into the linear covector and the symmetric inner matrix.

    Parameters
    ----------
    quad_covector : np.ndarray
            Vector containing linear and quadratic terms.
    d : int
            Dimension.

    Returns
    -------
    covector : np.ndarray
            Linear part of the covector.
    inner_mat : np.ndarray
            Symmetric d x d matrix for quadratic part.
    """
    covector = quad_covector[:d]
    quad_covector_pure = quad_covector[d:]
    inner_mat = np.zeros((d, d))
    row_inds, col_inds = np.triu_indices(d)
    for lin_ind in range(len(row_inds)):
        row = row_inds[lin_ind]
        col = col_inds[lin_ind]
        if row == col:
            inner_mat[row, col] = quad_covector_pure[lin_ind]
        else:
            inner_mat[row, col] = quad_covector_pure[lin_ind] / 2
            inner_mat[col, row] = quad_covector_pure[lin_ind] / 2

    return covector, inner_mat


def sample_from_ball_individual(d):
    """
    Sample one vector uniformly from the d-dimensional unit ball.

    Parameters
    ----------
    d : int
            Dimension.

    Returns
    -------
    x : np.ndarray
            Random vector in R^d, ||x|| <= 1.
    """
    # Do this by rejection sampling
    while True:
        x = 2 * np.random.rand(d) - np.ones(d)
        if np.linalg.norm(x) <= 1:
            return x


def sample_from_ball(d, n):
    """
    Sample n vectors uniformly from the d-dimensional unit ball.

    Parameters
    ----------
    d : int
            Dimension.
    n : int
            Number of samples.

    Returns
    -------
    X : np.ndarray
            Array of shape (n, d) with samples.
    """
    X_pre = []
    for _ in range(n):
        x = sample_from_ball_individual(d)
        X_pre.append(x)

    return np.vstack(X_pre)


def sample_from_ellipsoid_individual(A, b, c):
    """
    Sample one vector uniformly from an ellipsoid specified by quadratic form.

    Parameters
    ----------
    A : np.ndarray
            Symmetric matrix describing the ellipsoid.
    b : np.ndarray
            Shift vector.
    c : float
            Scaling coefficient.

    Returns
    -------
    x : np.ndarray
            Sample point inside ellipsoid.
    """
    d = len(b)
    # Sample from ball
    x = sample_from_ball_individual(d)
    # Change coordnates to get ellipsoid
    A_star = A / c
    b_star = b / c
    A_star_inv = np.linalg.inv(A_star)
    x = sqrtm(A_star) @ x
    x += A_star_inv @ b_star / 2

    return x


def sample_from_ellipsoid(A, b, c, n):
    """
    Sample n points from the ellipsoid specified by A, b, c.

    Parameters
    ----------
    A : np.ndarray
            Symmetric matrix describing the ellipsoid.
    b : np.ndarray
            Shift vector.
    c : float
            Scaling coefficient.
    n : int
            Number of samples.

    Returns
    -------
    X : np.ndarray
            Array of n samples inside the ellipsoid.
    """
    d = b.shape
    # Sample from ball
    X = sample_from_ball(d, n)
    # Change coordnates to get ellipsoid
    A_star = A / c
    b_star = b / c
    A_star_inv = np.linalg.inv(A_star)
    X = X @ sqrtm(A_star)
    X += A_star_inv @ b_star / 2

    return X

import warnings
import itertools as it

import numpy as np
from pymanopt.manifolds import Grassmann

warnings.filterwarnings("error")


class ConjugateTupleDict:
    """
    Dictionary-like helper class for Grassmann manifold computations.

    For a tuple representing the indices of selected subspace coordinates,
    returns the complementary tuple of indices not included in the key,
    caching the result for efficiency.

    Parameters
    ----------
    n : int
            Total number of dimensions in ambient space.
    k : int
            Number of selected indices (subspace dimension).

    Attributes
    ----------
    book : dict
            Cache mapping input tuples to conjugate tuples.
    """

    def __init__(self, n, k):
        self.n = n
        self.k = k
        self.book = {}

    def __getitem__(self, key):
        try:
            return self.book[key]
        except KeyError:
            assert isinstance(key, tuple)
            assert len(key) == self.k
            item = tuple(j for j in range(self.n) if j not in key)
            self.book[key] = item
            return item


class BlockwiseIndicesDict:
    """
    Compute the Grassmannian distance between two subspaces spanned
    by the columns of X and Y, following Lemma 5 from Neretin (Jordan angles).

    Parameters
    ----------
    X : ndarray, shape (n, k)
            Orthonormal basis matrix for the first subspace.
    Y : ndarray, shape (n, k)
            Orthonormal basis matrix for the second subspace.

    Returns
    -------
    float
            Riemannian distance between the subspaces on the (n, k) Grassmann manifold.

    Raises
    ------
    ValueError
            If the matrix spectrum computation fails due to numerical instability.
    """

    def __init__(self, n, k):
        self.n = n
        self.k = k
        self.book = {}

    def __getitem__(self, key):
        try:
            return self.book[key]
        except KeyError:
            assert isinstance(key, tuple)
            assert len(key) == self.k
            # Get blockwise indices of n-dim indices
            ind = 0
            ind_conj = 0
            inds_blockwise = []
            for j in range(self.n):
                if j in key:
                    inds_blockwise.append(ind)
                    ind += 1
                else:
                    inds_blockwise.append(ind_conj)
                    ind_conj += 1
            # Save inds_blockwise
            self.book[key] = inds_blockwise

            return inds_blockwise


def QA_from_A(A, I_nmk):
    """
    Constructs a blockwise transformation matrix for Grassmann chart coordinates.

    This function is used when changing charts or updating chart coordinates in an
    atlas-based representation of the Grassmann manifold. It takes a matrix of chart
    coordinates and uses SVD-based formulas to compute a transformation suitable
    for blockwise update or transition.

    Parameters
    ----------
    A : ndarray, shape (n-k, k)
            Matrix of chart coordinates.
    I_nmk : ndarray, shape (n-k, n-k)
            Identity matrix for the complementary block.

    Returns
    -------
    ndarray
            Block matrix implementing the required transformation for chart update on Grassmann manifold.
    """
    V_AAT, rt_Lam, V_ATA = np.linalg.svd(A, full_matrices=False)
    Lam = rt_Lam**2
    rt_inv_I_ATA = V_ATA.T @ np.diag((1 + Lam) ** (-1 / 2)) @ V_ATA
    V_AAT_orth = I_nmk - (V_AAT @ V_AAT.T)
    rt_inv_I_AAT = V_AAT @ np.diag((1 + Lam) ** (-1 / 2)) @ V_AAT.T + V_AAT_orth
    return np.block(
        [[rt_inv_I_ATA, -A.T @ rt_inv_I_AAT], [A @ rt_inv_I_ATA, rt_inv_I_AAT]]
    )


def grass_dist(X, Y):
    """
    Computes the Grassmannian (geodesic) distance between two subspaces
    spanned by the columns of matrices X and Y, using Jordan angles.

    Implements Lemma 5 from Neretin via SVD eigendecomposition. The distance
    is the square root of the sum of the squared principal angles (arccos values
    of singular values derived from X and Y). Numerical instabilities and out-of-range
    values are handled explicitly.

    Parameters
    ----------
    X : ndarray, shape (n, k)
            Orthonormal basis for the first subspace.
    Y : ndarray, shape (n, k)
            Orthonormal basis for the second subspace.

    Returns
    -------
    float
            The geometric (geodesic) distance between the two subspaces on the Grassmann manifold.

    Raises
    ------
    ValueError
            If the principal angles extraction fails due to spectrum issues.
    """
    U = X.T @ X
    V = Y.T @ Y
    W = X.T @ Y
    U_inv = np.linalg.inv(U)
    V_inv = np.linalg.inv(V)
    # Compute matrix whose spectrum we will compute
    mat = U_inv @ W @ V_inv @ W.T
    Lambda_sqr_pre, _ = np.linalg.eig(mat)
    # Take real part because small imaginary numbers arise
    # from numerical error
    Lambda_sqr = np.real(Lambda_sqr_pre)
    # Lambda_sqr[Lambda_sqr < 0] = 0
    try:
        Lambda = np.sqrt(Lambda_sqr)
    except RuntimeWarning:
        raise ValueError(str(Lambda_sqr))
    # Trim entries in Lambda to 1.0 or below to avoid
    # error in the arccos call
    for j, val in enumerate(Lambda):
        if val > 1.0:
            Lambda[j] = 1.0

    return np.sqrt(np.sum(np.arccos(Lambda) ** 2))


class GrassmannAtlasGraph:
    """
    Represents an atlas-graph structure for the Grassmann manifold.

    Facilitates transitions between different chart (coordinate system) representations
    for benchmarking and geometric computations on the Grassmann manifold.
    Used to support atlas-based update rules and runtime comparison for online Frechet mean estimation.

    Parameters
    ----------
    n : int
            Ambient space dimension.
    k : int
            Subspace dimension.

    Attributes
    ----------
    I_k : ndarray
            Identity matrix for size k.
    I_nmk : ndarray
            Identity matrix for size n-k.
    conjugate_tuples : ConjugateTupleDict
            Caches conjugate tuples for index manipulations.
    blockwise_inds : BlockwiseIndicesDict
            Caches blockwise index assignments per chart.
    transitions : list of tuple
            Enumerates possible transitions for neighbor charts.
    """

    def __init__(self, n, k):
        self.n = n
        self.k = k
        self.I_k = np.eye(k)
        self.I_nmk = np.eye(n - k)

        self.conjugate_tuples = ConjugateTupleDict(n, k)
        self.blockwise_inds = BlockwiseIndicesDict(n, k)

        self.transitions = list(it.product(list(range(k)), list(range(n - k))))

    def get_neighbor(self, start_ind, stop_ind, ind_tuple):
        """
        Computes the neighboring chart indices by swapping specified entries.

        Used for navigating the atlas to transition between nearby charts.

        Parameters
        ----------
        start_ind : int
                Index within current chart to be swapped out.
        stop_ind : int
                Index from the conjugate tuple to be swapped in.
        ind_tuple : tuple of int
                Current chart indices, sorted ascending.

        Returns
        -------
        tuple of int
                Chart indices after the transition, sorted ascending.

        Notes
        -----
        The returned tuple is sorted. Chart tuples are used as keys into
        ``conjugate_tuples`` and ``blockwise_inds``, which build the conjugate
        and the blockwise index map by sweeping ``range(n)`` in ascending
        order; a chart tuple that is not itself sorted therefore indexes a
        different chart than it names. ``find_chart`` sorts for the same
        reason.
        """
        start_true = ind_tuple[start_ind]
        stop_true = self.conjugate_tuples[ind_tuple][stop_ind]
        swapped = (ind if ind != start_true else stop_true for ind in ind_tuple)
        return tuple(sorted(swapped))

    def ind_tuple_to_perm_mat(self, ind_tuple):
        """
        Constructs a permutation matrix encoding the relationship between chart basis ordering
        and sorted ambient coordinates.

        Currently not used in the main benchmarks; included for completeness.

        Parameters
        ----------
        ind_tuple : tuple of int
                Indices representing the chart.

        Returns
        -------
        ndarray, shape (n, n)
                Permutation matrix mapping basis ordering.
        """
        conj_tuple = self.conjugate_tuples[ind_tuple]
        full_tuple = ind_tuple + conj_tuple
        mat = np.zeros((self.n, self.n), dtype=int)
        for j, j_prime in enumerate(full_tuple):
            mat[j_prime, j] = 1
        return mat

    def transition_map(self, start_chart, trans, A):
        """
        Applies a chart transition in Ehresmann coordinates.

        Re-expresses a point given in chart ``start_chart`` in the neighbouring
        chart reached by ``trans``, without leaving chart coordinates: the
        subspace itself is untouched, only the coordinates naming it change.

        Parameters
        ----------
        start_chart : tuple of int
                Current chart indices, sorted ascending.
        trans : tuple (start_ind, stop_ind)
                ``start_ind`` is a position in ``start_chart`` (the ambient
                index leaving the chart); ``stop_ind`` is a position in the
                conjugate tuple (the ambient index entering it).
        A : ndarray, shape (n-k, k)
                Chart coordinates of the current point.

        Returns
        -------
        ndarray, shape (n-k, k)
                Coordinates of the same point in ``get_neighbor(*trans,
                start_chart)``.

        Raises
        ------
        np.linalg.LinAlgError
                If ``A[stop_ind, start_ind] == 0``, in which case the point
                does not lie in the target chart's domain. See Notes.

        Notes
        -----
        A point of :math:`\\mathbf{Gr}_{n,k}` in chart :math:`c` is the column
        space of the ambient matrix :math:`M` whose rows at positions
        :math:`c` are the identity and whose rows at positions
        :math:`\\bar{c}` are :math:`A`. Passing to chart :math:`c'` means
        renormalizing so the identity block sits at :math:`c'` instead:

        .. math:: A' = M_{\\bar{c}'} \\, (M_{c'})^{-1}.

        Both row selections are taken in ascending ambient order, matching
        ``chart_coords_to_spanning_matrix``, so ``A'`` is a valid coordinate
        vector for the sorted target chart.

        :math:`M_{c'}` is the identity with one row replaced by
        :math:`a = A[\\text{stop\\_ind}]`, up to a row permutation, so
        :math:`\\det M_{c'} = \\pm a[\\text{start\\_ind}]`. It is singular
        exactly when that entry vanishes, which is the geometric statement
        that the subspace is not in the target chart's domain -- the
        transition is genuinely undefined there, not merely numerically
        awkward.
        """
        start_ind, stop_ind = trans
        conj = self.conjugate_tuples[start_chart]

        pivot = A[stop_ind, start_ind]
        if pivot == 0.0:
            raise np.linalg.LinAlgError(
                "point is not in the domain of the target chart: "
                f"A[{stop_ind}, {start_ind}] == 0"
            )

        # Row of the ambient spanning matrix at each ambient index, without
        # materializing the full n x k matrix: chart indices carry rows of the
        # identity, conjugate indices carry rows of A.
        chart_pos = {ind: j for j, ind in enumerate(start_chart)}
        conj_pos = {ind: j for j, ind in enumerate(conj)}

        def ambient_row(ind):
            if ind in chart_pos:
                return self.I_k[chart_pos[ind], :]
            return A[conj_pos[ind], :]

        stop_chart = self.get_neighbor(start_ind, stop_ind, start_chart)
        stop_conj = self.conjugate_tuples[stop_chart]

        M_new_chart = np.stack([ambient_row(ind) for ind in stop_chart])
        M_new_conj = np.stack([ambient_row(ind) for ind in stop_conj])

        return np.linalg.solve(M_new_chart.T, M_new_conj.T).T

    def ingest_spanning_matrix(self, Y, chart=None):
        """
        Converts a full-rank matrix into chart coordinates for a given chart containing its columnspace.

        Parameters
        ----------
        Y : ndarray, shape (n, k)
                Spanning matrix of the k-subspace.
        chart : tuple of int, optional
                Chart indices; if not provided, a chart is selected based on proximity.

        Returns
        -------
        Y_chart : ndarray, shape (n-k, k)
                Chart coordinates for subspace.
        chart : tuple of int
                Chosen chart indices.
        """
        assert Y.shape == (self.n, self.k)
        if chart is None:
            chart = self.find_chart(Y)
        Y_rest = Y[chart, :]
        Y_col = Y @ np.linalg.inv(Y_rest)
        return Y_col[self.conjugate_tuples[chart], :], chart

    def chart_coords_to_spanning_matrix(self, Y_pre, chart):
        """
        Converts chart coordinates for a subspace back into a columnspanning matrix representation.

        Parameters
        ----------
        Y_pre : ndarray, shape (n-k, k)
                Chart coordinates.
        chart : tuple of int
                Chart indices.

        Returns
        -------
        Y : ndarray, shape (n, k)
                Spanning matrix in ambient space.
        """
        # Get blockwise indices
        block_inds = self.blockwise_inds[chart]
        # Populate spanning matrix
        Y = np.zeros((self.n, self.k))
        for j in range(self.n):
            j_prime = block_inds[j]
            if j in chart:
                Y[j, :] = self.I_k[j_prime, :]
            else:
                Y[j, :] = Y_pre[j_prime, :]

        return Y

    def find_chart(self, Y):
        """
        Identifies the chart whose center is closest to the column space of Y.

        Uses a greedy approach that maximizes the diagonal values of the orthogonal projection
        matrix associated with Y.

        Parameters
        ----------
        Y : ndarray, shape (n, k)
                Spanning matrix for current subspace.

        Returns
        -------
        tuple of int
                Chart indices selected via greedy maximization.
        """
        YTY_inv = np.linalg.inv(Y.T @ Y)
        proj_mat = Y @ YTY_inv @ Y.T

        proj_diag = list(np.diag(proj_mat))
        inds_pre = []
        for _ in range(self.k):
            ind = np.argmax(proj_diag)
            inds_pre.append(ind)
            proj_diag[ind] = 0.0
        # Return sorted tuple of inds
        inds_pre.sort()

        return tuple(inds_pre)


class GiFEE_manopt:
    """
    Implements the GiFEE algorithm for online Frechet mean estimation
    on the Grassmann manifold using pymanopt (Stiefel representation).

    Incrementally updates a Frechet mean estimator for streaming Grassmann samples
    using the geodesic update rule specified by Chakraborty et al.

    Parameters
    ----------
    X_0 : ndarray, shape (n, k)
            Initial observation matrix (Stiefel).

    Attributes
    ----------
    n : int
            Ambient space dimension.
    k : int
            Subspace dimension.
    U_0 : ndarray, shape (n, k)
            Orthonormal Stiefel matrix for initial mean.
    U : ndarray, shape (n, k)
            Current approximant to the Frechet mean.
    n_obs : int
            Number of samples observed.
    manopt : pymanopt Grassmann manifold instance.
    I_n : ndarray, shape (n, n)
            Cached identity matrix.
    """

    def __init__(self, X_0):
        # self.n is ambient dimension, self.k is subspace dimension
        self.n, self.k = X_0.shape
        # store first observation
        self.U_0 = self.ingest_stiefel_matrix(X_0)
        # store moving approximant of Frechet mean
        self.U = self.U_0.copy()
        # Number of points observed
        self.n_obs = 1
        # Pymanopt manifold instance
        self.manopt = Grassmann(self.n, self.k)
        # Cache n x n identity
        self.I_n = np.eye(self.n)

    def ingest_stiefel_matrix(self, X):
        """
        Converts input matrix X to an orthonormal basis using QR decomposition.

        Parameters
        ----------
        X : ndarray, shape (n, k)
                Stiefel matrix.

        Returns
        -------
        Q : ndarray, shape (n, k)
                Orthonormal Stiefel matrix.
        """
        Q, _ = np.linalg.qr(X)
        return Q

    def U_Sig_V_from_XY(self, X, Y):
        """
        Computes the SVD-based factors required for GiFEE geodesic update.

        Follows the procedure from Chakraborty et al.:
        Given current and incoming Stiefel matrices X and Y,
        computes the update operand and its singular value decomposition.

        Parameters
        ----------
        X : ndarray, shape (n, k)
                Current mean estimator.
        Y : ndarray, shape (n, k)
                Incoming sample.

        Returns
        -------
        U : ndarray
                Left singular vectors (update direction).
        Sig_diag : ndarray
                Singular values (principal angles).
        VT : ndarray
                Right singular vectors.
        """
        # See page 4231 of the Chakraborty paper; X.T @ Y should be
        # invertible
        XTX = X.T @ X
        XTX_inv = np.linalg.inv(XTX)
        XTY = X.T @ Y
        XTY_inv = np.linalg.inv(XTY)
        X_XTX_inv_XT = X @ XTX_inv @ X.T
        left_factor = self.I_n - X_XTX_inv_XT
        right_factor = Y @ XTY_inv
        svd_operand = left_factor @ right_factor
        U, Sig_diag, VT = np.linalg.svd(svd_operand)
        return U[:, : self.k], Sig_diag, VT

    def observe_and_update(self, X):
        """
        Incorporates a new observation via the GiFEE update,
        advancing the online Frechet mean estimate.

        Parameters
        ----------
        X : ndarray, shape (n, k)
                New estimator, as columnspanning matrix.
        """
        Q = self.ingest_stiefel_matrix(X)
        U, Sig_diag, VT = self.U_Sig_V_from_XY(self.U, Q)
        omega = 1 / (self.n_obs + 1)
        cos_Theta = np.diag(np.cos(omega * Sig_diag))
        sin_Theta = np.diag(np.sin(omega * Sig_diag))
        # Move along geodesic according to GiFEE algorithm
        geo_trans = self.U @ VT.T @ cos_Theta + U @ sin_Theta
        # Update current Frechet mean approximant
        self.U = self.ingest_stiefel_matrix(geo_trans)
        # increment number of observations
        self.n_obs += 1


class GiFEE_manopt_tru:
    """
    Implements GiFEE with true exponential map-based updates via pymanopt.

    Uses the logarithmic and exponential maps on the manifold for each update.

    Parameters
    ----------
    X_0 : ndarray (n, k)
            Initial observation matrix.

    Attributes
    ----------
    n, k, U_0, U, n_obs, manopt, I_n
            As in GiFEE_manopt.
    """

    def __init__(self, X_0):
        self.n, self.k = X_0.shape
        self.U_0 = self.ingest_stiefel_matrix(X_0)
        self.U = self.U_0.copy()
        self.n_obs = 1
        self.manopt = Grassmann(self.n, self.k)
        self.I_n = np.eye(self.n)

    def ingest_stiefel_matrix(self, X):
        """
        Converts input matrix X to an orthonormal basis using QR decomposition.

        Parameters
        ----------
        X : ndarray, shape (n, k)
                Stiefel matrix.

        Returns
        -------
        Q : ndarray, shape (n, k)
                Orthonormal Stiefel matrix.
        """
        Q, _ = np.linalg.qr(X)
        return Q

    def observe_and_update(self, X):
        """
        Advance the Frechet mean estimate along the geodesic between current mean and new observation using exp/log maps.

        Parameters
        ----------
        X : ndarray, shape (n, k)
                New estimator, as columnspanning matrix.
        """
        Q = self.ingest_stiefel_matrix(X)
        logQ = self.manopt.log(self.U, Q)
        omega = 1 / (self.n_obs + 1)
        self.U = self.manopt.exp(self.U, omega * logQ)
        self.n_obs += 1


class GiFEE_manopt_ret:
    """
    Implements GiFEE using manifold retraction (an alternative to the exponential map) for updates, via pymanopt.

    Parameters and attributes are as in GiFEE_manopt_tru.

    Parameters
    ----------
    X_0 : ndarray (n, k)
            Initial observation matrix.

    Attributes
    ----------
    n, k, U_0, U, n_obs, manopt, I_n
            As in GiFEE_manopt.
    """

    def __init__(self, X_0):
        self.n, self.k = X_0.shape
        self.U_0 = self.ingest_stiefel_matrix(X_0)
        self.U = self.U_0.copy()
        self.n_obs = 1
        self.manopt = Grassmann(self.n, self.k)
        self.I_n = np.eye(self.n)

    def ingest_stiefel_matrix(self, X):
        """
        Converts input matrix X to an orthonormal basis using QR d>

        Parameters
        ----------
        X : ndarray, shape (n, k)
                Stiefel matrix.

        Returns
        -------
        Q : ndarray, shape (n, k)
                Orthonormal Stiefel matrix.
        """
        Q, _ = np.linalg.qr(X)
        return Q

    def observe_and_update(self, X):
        """
        Advances the mean estimate using retraction instead of the exponential map.

        Parameters
        ----------
        X : ndarray, shape (n, k)
                New estimator, as columnspanning matrix.
        """
        Q = self.ingest_stiefel_matrix(X)
        logQ = self.manopt.log(self.U, Q)
        omega = 1 / (self.n_obs + 1)
        self.U = self.manopt.retraction(self.U, omega * logQ)
        self.n_obs += 1


class liang_class:
    """
    Implements Oja's rule for online subspace estimation on the Grassmann manifold,
    following Liang (2022).

    Provides a stochastic first-order update method for streaming samples,
    benchmarking against GiFEE and other Riemannian optimizers.

    Parameters
    ----------
    X_0 : ndarray, shape (n, k)
            Initial subspace/sample (not necessarily orthonormal).
    gamma : float, optional
            Initial learning rate (default: 0.1).

    Attributes
    ----------
    n : int
            Ambient space dimension.
    k : int
            Subspace dimension.
    U_0 : ndarray, shape (n, k)
            Initial orthonormalized subspace.
    U : ndarray, shape (n, k)
            Current subspace estimator.
    n_obs : int
            Number of samples processed.
    """

    def __init__(self, X_0, gamma=0.1):
        self.n, self.k = X_0.shape
        self.U_0 = self.ingest_stiefel_matrix(X_0)
        self.U = self.U_0.copy()
        self.n_obs = 1

    def ingest_stiefel_matrix(self, X):
        """
        Convert incoming matrix to an orthonormal basis using QR decomposition.

        Parameters
        ----------
        X : ndarray, shape (n, k)

        Returns
        -------
        Q : ndarray, shape (n, k)
                Orthonormalized matrix.
        """
        Q, _ = np.linalg.qr(X)
        return Q

    def observe_and_update(self, X):
        """
        Perform a single online update step with a new sample.

        Implements:
                U_{t+1} = QR( U_t + gamma * X_t X_t^T U_t )

        Parameters
        ----------
        X : ndarray, shape (n, k)
                New incoming sample.

        Updates internal subspace and increments sample counter.
        """
        gamma = 1 / (self.n_obs + 1)
        Z = self.U.T @ X
        U_tilde = self.U + gamma * X @ Z.T
        self.U, _ = np.linalg.qr(U_tilde)
        self.n_obs += 1


class PseudoGiFEE_atlas:
    """
    Naive generalization of the GiFEE algorithm using an Atlas (i.e., our)
    coordinate system for the Grassmann manifold.

    Uses blockwise coordinate updates and triggers chart transitions when necessary.
    Serves as a runtime and qualitative baseline for atlas-based online Frechet mean estimation.

    Parameters
    ----------
    X_0 : ndarray, shape (n, k)
            Initial sample.
    cap : float, optional
            Cap for regularizing singular values in SVD (default: 1e4).
    trans : float, optional
            Threshold for chart transition (default: 5).

    Attributes
    ----------
    n, k : int
            Dimensions of the manifold.
    atlas_graph : GrassmannAtlasGraph
            Atlas instance.
    U_0 : ndarray
            Initial chart coordinates.
    U : ndarray
            Current chart coordinates.
    chart : tuple of int
            Current chart indices.
    n_obs : int
            Number of samples so far.
    cap_mat : ndarray
            Largest permitted SVD values, for numerical stability purposes.
    Qa, QaT_u, QaT_u_inv, QaT_l : ndarrays
            Cached matrices for projections and transitions.
    beacon : bool
            Chart transition indicator.
    """

    def __init__(self, X_0, cap=1e4, trans=5):
        # self.n is the ambient dimension, self.k is the subspace dimension
        self.n, self.k = X_0.shape
        # atlas-graph instance
        self.atlas_graph = GrassmannAtlasGraph(self.n, self.k)
        # store first observation
        self.U_0, self.chart_0 = self.atlas_graph.ingest_spanning_matrix(X_0)
        # Store current state
        self.U = self.U_0.copy()
        self.chart = self.chart_0
        # Number of points observed
        self.n_obs = 1
        # Cap matrix
        self.cap_mat = np.array([cap] * self.k)
        self.trans = trans
        self.Qa = np.eye(self.n)
        self.QaT_u = self.Qa.T[self.chart, :]
        self.QaT_u_inv = self.QaT_u.T.copy()
        conj = self.atlas_graph.conjugate_tuples[self.chart]
        self.QaT_l = self.Qa.T[conj, :]
        self.beacon = True

    # @profile
    def observe_and_update(self, X):
        """
        Update current chart coordinates using a new sample.
        Includes SVD-based normalization and triggers atlas chart transition if needed.

        Parameters
        ----------
        X : ndarray, shape (n, k)
                New sample.

        Modifies internal chart coordinate and may trigger chart change.
        """
        Xu = self.QaT_u @ X
        Xl = self.QaT_l @ X
        Xu_inv = np.linalg.inv(Xu)
        Xl_adj = Xl @ Xu_inv
        Q_X, _ = np.linalg.qr(X)
        Xl_adj_left = self.QaT_l @ Q_X
        Xl_adj_right_pre = self.QaT_u @ Q_X
        Xl_adj_right = np.linalg.inv(Xl_adj_right_pre)
        Xl_adj = Xl_adj_left @ Xl_adj_right

        omega = 1 / (self.n_obs + 1)

        self.U += omega * (Xl_adj - self.U)

        ### change chart if necessary
        if np.any(np.abs(self.U) >= 1):
            spanner_pre = self.atlas_graph.chart_coords_to_spanning_matrix(
                self.U, self.chart
            )
            spanner = self.Qa @ spanner_pre
            cand_U, cand_chart = self.atlas_graph.ingest_spanning_matrix(spanner)
            perm_mat = self.atlas_graph.ind_tuple_to_perm_mat(cand_chart)
            self.Qa = perm_mat @ QA_from_A(cand_U, self.atlas_graph.I_nmk) @ perm_mat.T
            self.U = np.zeros((self.n - self.k, self.k))
            self.chart = cand_chart
            self.QaT_u = self.Qa.T[self.chart, :]
            self.QaT_u_inv = np.linalg.pinv(self.QaT_u)
            conj = self.atlas_graph.conjugate_tuples[self.chart]
            self.QaT_l = self.Qa.T[conj, :]
            self.beacon = True
        else:
            self.beacon = False
        self.n_obs += 1


def random_stiefel_matrix(n, k, sig=0.1):
    """
    Generates a perturbed Stiefel matrix for use in synthetic Grassmann samples.

    Useful for initializing benchmark experiments, as it simulates random subspaces
    close to the identity block.

    Parameters
    ----------
    n : int
            Ambient dimension.
    k : int
            Subspace dimension.
    sig : float, optional
            Standard deviation for Gaussian noise added to identity block (default: 0.1).

    Returns
    -------
    ndarray, shape (n, k)
            Random Stiefel matrix.
    """
    I_k = np.eye(k)
    zeros = np.zeros((n - k, k))
    base = np.vstack([I_k, zeros])

    perturbation = np.random.randn(n, k) * sig

    return base + perturbation


def sample_by_power_trans_dist_transform(X_0, p, n_samples):
    """
    Generates samples from a power-transformed distribution on the Grassmann manifold.

    For each sample, takes a random point, computes the distance from center, and
    "shrinks" the distance using a power transform of its proportion to the max possible
    Grassmann distance.

    Parameters
    ----------
    X_0 : ndarray, shape (n, k)
            Centerpoint (orthonormal matrix).
    p : int
            Power for scaling transform.
    n_samples : int
            Number of samples.

    Returns
    -------
    Xs : list of ndarray
            Transformed Grassmann samples.
    """
    n, k = X_0.shape
    dist_max = np.pi / 2 * np.sqrt(k)
    mfld = Grassmann(n, k)
    Xs = []
    for _ in range(n_samples):
        X_pre = mfld.random_point()
        dist = grass_dist(X_0, X_pre)
        prop = dist / dist_max
        fac = prop**p
        vec = mfld.log(X_0, X_pre)
        X = mfld.exp(X_0, fac * vec)
        Xs.append(X)
    return Xs
    n, k = X_0.shape
    # Cache maximum distance between two points on the
    # (n,k)-Grassmannian
    dist_max = np.pi / 2 * np.sqrt(k)
    # Generate instance of (n,k)-Grassmannian
    mfld = Grassmann(n, k)
    # Collect points
    Xs = []
    for _ in range(n_samples):
        # Sample point from uniform distribution
        X_pre = mfld.random_point()
        # Compute distance from center point
        dist = grass_dist(X_0, X_pre)
        # Compute proportion of dist_max
        prop = dist / dist_max
        # Compute scaling factor
        fac = prop**p
        # Compute logarithm
        vec = mfld.log(X_0, X_pre)
        # Compute new point
        X = mfld.exp(X_0, fac * vec)
        Xs.append(X)
    return Xs

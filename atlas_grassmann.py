import warnings
import itertools as it
import numpy as np
import networkx as nx
from pymanopt import Problem
from pymanopt.manifolds import Grassmann
from pymanopt.function import autograd
from pymanopt.optimizers import SteepestDescent
from tqdm import tqdm

warnings.filterwarnings("error")

def red_herring():
	pass

class ConjugateTupleDict:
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
	def __init__(self, n, k):
		self.n = n
		self.k = k
		self.book = {}

	def __getitem__(self, key):
		try:
			return self.book[key]
		except:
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


def QA_from_A(A):
	ATA = A.T @ A
	AAT = A @ A.T
	Lam_ATA, V_ATA = np.linalg.eigh(ATA)
	Lam_AAT, V_AAT = np.linalg.eigh(AAT)
	rt_inv_I_ATA = V_ATA @ np.diag((1+Lam_ATA)**(-1/2)) @ V_ATA.T
	rt_inv_I_AAT = V_AAT @ np.diag((1+Lam_AAT)**(-1/2)) @ V_AAT.T
	return np.block([[rt_inv_I_ATA, -A.T @ rt_inv_I_AAT],
				[A @ rt_inv_I_ATA, rt_inv_I_AAT]])

def grass_dist(X, Y):
	"""X, Y should be NumPy arrays of shape (n, k).
	Computes Grassmann distance via Jordan angles using
	Lemma 5 from Neretin."""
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
	#Lambda_sqr[Lambda_sqr < 0] = 0
	try:
		Lambda = np.sqrt(Lambda_sqr)
	except RuntimeWarning:
		raise ValueError(str(Lambda_sqr))
	# Trim entries in Lambda to 1.0 or below to avoid
	# error in the arccos call
	for j, val in enumerate(Lambda):
		if val > 1.0:
			Lambda[j] = 1.0

	return np.sqrt(np.sum(np.arccos(Lambda)**2))

class GrassmannAtlasGraph:
	def __init__(self, n, k):
		self.n = n
		self.k = k
		self.I_k = np.eye(k)

		base_inds = list(range(n))
		"""
		self.ind_tuples = set()
		for ind_tuple in it.product(*(k*base_inds)):
			cond = True
			for j in range(k-1):
				j_prime = j + 1
				if ind_tuple[j] >= ind_tuple[j_prime]:
					cond = False
			if cond:
				self.ind_tuples.add(ind_tuple)
		"""

		self.conjugate_tuples = ConjugateTupleDict(n, k)
		self.blockwise_inds = BlockwiseIndicesDict(n, k)

		self.transitions = list(it.product(list(range(k)), list(range(n - k))))

		"""
		self.graph = nx.Graph()
		self.graph.add_nodes_from(self.ind_tuples)
		for node in self.ind_tuples:
			for start_ind, stop_ind in self.transitions:
				other_node = self.get_neighbor(start_ind, stop_ind, node)
				self.graph.add_edge(node, other_node)
		"""

	def get_neighbor(self, start_ind, stop_ind, ind_tuple):
		start_true = ind_tuple[start_ind]
		stop_true = self.conjugate_tuples[ind_tuple][stop_ind]
		return tuple((ind if ind != start_true else stop_true) for ind in ind_tuple)

	def ind_tuple_to_perm_mat(self, ind_tuple):
		"""Currently not used...consider deleting"""
		conj_tuple = self.conjugate_tuples[ind_tuple]
		full_tuple = ind_tuple + conj_tuple
		mat = np.zeros((self.n, self.n), dtype=int)
		for j, j_prime in enumerate(full_tuple):
			mat[j_prime, j] = 1
		return mat

	def transition_map(self, start_chart, trans, A):
		start_ind, stop_ind = trans
		full_mat = np.vstack([self.I_k, A])
		row_rest = [(j if j != start_ind else stop_ind) for j in range(self.k)]
		row_rest_mat = full_mat[row_rest, :]
		adjusted_mat = full_mat @ np.linalg.inv(row_rest_mat)
		row_rest_conj = [j for j in range(self.n) if j not in row_rest]
		return adjusted_mat[row_rest_conj, :]

	def retraction_update_with_mag(self, A, B, mag, eps=1e-6, theta_upper=(5*np.pi/12)):
		ATA = A.T @ A
		Lam, V = np.linalg.eigh(ATA)
		rt_I_ATA = V @ np.diag(1 + Lam) @ V.T
		BTB_prime = rt_I_ATA @ B.T @ B @ rt_I_ATA
		Lam_prime, _ = np.linalg.eigh(BTB_prime)
		Lam_prime_sqrt = np.sqrt(Lam_prime)

		tau_upper = np.tan(theta_upper)
		tau_lower = 0.0
		"""
		if mag > np.pi/2:
			mag_eff_sqr = np.pi**2/4
		else:
			mag_eff_sqr = mag**2
		"""

		# bisection search for tau
		cond = False
		while not cond:
			tau_mid = (tau_upper + tau_lower)/2
			cand_mag = np.sum(np.arctan(tau_mid * Lam_prime_sqrt)**2)
			if cand_mag >= mag:
				tau_upper = tau_mid
			else:
				tau_lower = tau_mid
			if np.abs(cand_mag - mag) < eps:
				cond = True

		# TODO: finish function

	def retraction_update(self, A, B):
		ATA = A.T @ A
		Lam, V = np.linalg.eigh(ATA)
		rt_I_ATA = V @ np.diag(1 + Lam) @ V.T
		BTB_prime = rt_I_ATA @ B.T @ B @ rt_I_ATA
		Lam_prime, _ = np.linalg.eigh(BTB_prime)
		Lam_prime_sqrt = np.sqrt(Lam_prime)

		# TODO: finish function

	def ingest_spanning_matrix(self, Y, chart=None):
		"""Y should be a NumPy array of shape (n, k)"""
		assert Y.shape == (self.n, self.k)
		if chart == None:
			chart = self.find_chart(Y)
		Y_rest = Y[chart, :]
		Y_col = Y @ np.linalg.inv(Y_rest)
		return Y_col[self.conjugate_tuples[chart], :], chart

	def chart_coords_to_spanning_matrix(self, Y_pre, chart):
		"""Y_pre should be a NumPy array of shape (n-k, k)"""
		# Get conjugate tuples
		conj = self.conjugate_tuples[chart]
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
		"""Find chart whose centerpoint is closest to the
		othogonal projection onto the columnspace of Y. See
		writeup; this is tantamount to finding the largest
		diagonal entries of the projection."""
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

def grad_desc_grass_manopt(n, k):
	pass

def grad_desc_grass_atlas(n, k, X_0):
	pass

class GiFEE_manopt:
	"""
	Class for implementing the GiFEE algorithm from Chakraborty et al.
	using pymanopt.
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
		Represent Stiefel matrix X as orthonormal Stiefel matrix
		U using QR decompostion
		"""
		Q, _ = np.linalg.qr(X)
		return Q

	def U_Sig_V_from_XY(self, X, Y):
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
		return U[:, :self.k], Sig_diag, VT

	def observe_and_update(self, X):
		Q = self.ingest_stiefel_matrix(X)
		U, Sig_diag, VT = self.U_Sig_V_from_XY(self.U, Q)
		omega = 1/(self.n_obs+1)
		cos_Theta = np.diag(np.cos(omega * Sig_diag))
		sin_Theta = np.diag(np.sin(omega * Sig_diag))
		# Move along geodesic according to GiFEE algorithm
		geo_trans = self.U @ VT.T @ cos_Theta + U @ sin_Theta
		# Update current Frechet mean approximant
		self.U = self.ingest_stiefel_matrix(geo_trans)
		# increment number of observations
		self.n_obs += 1

class GiFEE_manopt_tru:
	def __init__(self, X_0):
		self.n, self.k = X_0.shape
		self.U_0 = self.ingest_stiefel_matrix(X_0)
		self.U = self.U_0.copy()
		self.n_obs = 1
		self.manopt = Grassmann(self.n, self.k)
		self.I_n = np.eye(self.n)

	def ingest_stiefel_matrix(self, X):
		Q, _ = np.linalg.qr(X)
		return Q

	def observe_and_update(self, X):
		Q = self.ingest_stiefel_matrix(X)
		logQ = self.manopt.log(self.U, Q)
		omega = 1/(self.n_obs + 1)
		self.U = self.manopt.exp(self.U, omega*logQ)
		self.n_obs += 1

class GiFEE_manopt_ret:
	def __init__(self, X_0):
		self.n, self.k = X_0.shape
		self.U_0 = self.ingest_stiefel_matrix(X_0)
		self.U = self.U_0.copy()
		self.n_obs = 1
		self.manopt = Grassmann(self.n, self.k)
		self.I_n = np.eye(self.n)

	def ingest_stiefel_matrix(self, X):
		Q, _ = np.linalg.qr(X)
		return Q

	def observe_and_update(self, X):
		Q = self.ingest_stiefel_matrix(X)
		logQ = self.manopt.log(self.U, Q)
		omega = 1/(self.n_obs + 1)
		self.U = self.manopt.retraction(self.U, omega*logQ)
		self.n_obs += 1

class liang_class:
	"""
	Class for implementing Oja's rule as given in Liang 2022
	"""
	def __init__(self, X_0, gamma=0.1):
		self.n, self.k = X_0.shape
		self.U_0 = self.ingest_stiefel_matrix(X_0)
		self.U = self.U_0.copy()
		self.n_obs = 1

	def ingest_stiefel_matrix(self, X):
		Q, _ = np.linalg.qr(X)
		return Q

	def observe_and_update(self, X):
		gamma = 1/(self.n_obs + 1)
		Z = self.U.T @ X
		U_tilde = self.U + gamma * X @ Z.T
		self.U, _ = np.linalg.qr(U_tilde)
		self.n_obs += 1

class PseudoGiFEE_atlas:
	"""
	Class for implementing a naive generalization of the GiFEE algorithm
	from Chakraborty et al. using the atlas_grassmann class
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
		self.cap_mat = np.array([cap]*self.k)
		self.trans = trans
		self.Qa = np.eye(self.n)
		self.QaT_u = self.Qa.T[self.chart, :]
		conj = self.atlas_graph.conjugate_tuples[self.chart]
		self.QaT_l = self.Qa.T[conj, :]
		self.beacon = True

	def observe_and_update(self, X):
		# Get block corresponding to indices in current chart
		Xu = X[self.chart, :]
		# Get block corresponding to chart coordinates post
		# Gaussian elimination
		conj = self.atlas_graph.conjugate_tuples[self.chart]
		Xl = X[conj, :]
		# Get coordinates of observed point
		Xu_inv = np.linalg.inv(Xu)
		Xl_adj = Xl @ Xu_inv
		# Get chart-distance between observed point and current
		#dist = np.linalg.norm(self.U - Xl_adj)
		# Update coordinate of current point
		### Compute omega
		omega = 1/(self.n_obs + 1)
		### update with Euclidean retraction
		self.U += omega*(Xl_adj - self.U)
		"""
		diff = Xl_adj - self.U
		if np.any(np.abs(diff) >= 2):
			self.U += omega*np.tan(Xl_adj - self.U)
		else:
			self.U += omega*diff
		"""
		### change chart if necessary
		if np.any(np.abs(self.U) >= 1):
			#if np.any(np.abs(self.U) >= 2):
			spanner = self.atlas_graph.chart_coords_to_spanning_matrix(self.U, self.chart)
			cand_U, cand_chart = self.atlas_graph.ingest_spanning_matrix(spanner)
			if cand_chart != self.chart:
				red_herring()
			self.U = cand_U
			self.chart = cand_chart
		# Increment number of observations
		self.n_obs += 1

	def observe_and_update_temp(self, X):
		"""
		X_prime = self.Qa.T @ X

		Xu = X_prime[self.chart, :]
		conj = self.atlas_graph.conjugate_tuples[self.chart]
		Xl = X_prime[conj, :]
		"""
		Xu = self.QaT_u @ X
		Xl = self.QaT_l @ X

		Xu_inv = np.linalg.inv(Xu)
		Xl_adj = Xl @ Xu_inv

		omega = 1/(self.n_obs + 1)

		self.U += omega*(Xl_adj - self.U)

		### change chart if necessary
		if np.any(np.abs(self.U) >= 1):
			spanner_pre = self.atlas_graph.chart_coords_to_spanning_matrix(self.U, self.chart)
			spanner = self.Qa @ spanner_pre
			cand_U, cand_chart = self.atlas_graph.ingest_spanning_matrix(spanner)
			perm_mat = self.atlas_graph.ind_tuple_to_perm_mat(cand_chart)
			#self.Qa = perm_mat @ QA_from_A(cand_U) @ perm_mat
			self.Qa = perm_mat @ QA_from_A(cand_U) @ perm_mat.T
			self.U = np.zeros((self.n - self.k, self.k))
			self.chart = cand_chart
			self.QaT_u = self.Qa.T[self.chart, :]
			conj = self.atlas_graph.conjugate_tuples[self.chart]
			self.QaT_l = self.Qa.T[conj, :]
			self.beacon = True
		else:
			self.beacon = False
		self.n_obs += 1

	def observe_and_update_redux(self, X):
		# Get block corresponding to indices in current chart
		Xu = X[self.chart, :]
		# Get block corresponding to chart coordinates post
		# Gaussian elimination
		conj = self.atlas_graph.conjugate_tuples[self.chart]
		Xl = X[conj, :]
		# Get SVD of Xu
		U, s, Vh = np.linalg.svd(Xu)
		s_inv = 1 / s
		s_inv_cap = np.min([s_inv, self.cap_mat], axis=0)
		#Xl_adj = Xl @ Vh.T @ np.diag(s_inv) @ U.T
		Xl_adj = Xl @ Vh.T @ np.diag(s_inv_cap) @ U.T
		#U, S, Vh = np.linalg.svd(Xu)
		# Get coordinates of observed point
		#Xu_inv = np.linalg.inv(Xu)
		#Xl_adj = Xl @ Xu_inv
		# Get chart-distance between observed point and current
		#dist = np.linalg.norm(self.U - Xl_adj)
		# Update coordinate of current point
		### Compute omega
		omega = 1/(self.n_obs + 1)
		### update with Euclidean retraction
		self.U += omega*(Xl_adj - self.U)
		"""
		diff = Xl_adj - self.U
		if np.any(np.abs(diff) >= 2):
			self.U += omega*np.tan(Xl_adj - self.U)
		else:
			self.U += omega*diff
		"""
		### change chart if necessary
		if np.any(np.abs(self.U) >= self.trans):
			spanner = self.atlas_graph.chart_coords_to_spanning_matrix(self.U, self.chart)
			cand_U, cand_chart = self.atlas_graph.ingest_spanning_matrix(spanner)
			if cand_chart != self.chart:
				red_herring()
			self.U = cand_U
			self.chart = cand_chart
		# Increment number of observations
		self.n_obs += 1

def random_stiefel_matrix(n, k, sig=0.1):
	I_k = np.eye(k)
	zeros = np.zeros((n-k, k))
	base = np.vstack([I_k, zeros])

	perturbation = np.random.randn(n, k) * sig

	return base + perturbation

def GiFEE_experiment(n, k, n_iters=10000, seed=42, sig=0.1):
	# Set random seed
	np.random.seed(seed)
	# Get initial point
	X_0 = random_stiefel_matrix(n, k, sig=sig)
	# Initialize GiFEE class and quasi-GiFEE class
	gifee = GiFEE_manopt(X_0)
	quasi = PseudoGiFEE_atlas(X_0)

	# Create logs for updates
	Xs = []
	gifee_log = []
	quasi_mat_log = []
	quasi_chart_log = []
	for _ in tqdm(range(n_iters)):
		# Do one iteration
		X = random_stiefel_matrix(n, k, sig=sig)
		gifee.observe_and_update(X)
		quasi.observe_and_update(X)

		# Log updates
		Xs.append(X)
		gifee_log.append(gifee.U.copy())
		quasi_mat_log.append(quasi.U.copy())
		quasi_chart_log.append(quasi.chart)

	return Xs, gifee_log, quasi_mat_log, quasi_chart_log

def uniform_sample_from_grassmann_ball(X_0, rad, n_samples,
					seed=False):
	"""
	X_0 should be an orthogonal Stiefel matrix of shape (n, k).
	rad should be the Grassmann distance from X_0 used to
	determine acceptance or rejection in rejection sampling.
	n_samples is...well, the number of samples.
	"""
	n, k = X_0.shape
	# If random number seed is not specified,
	# set the seed to n*k
	if not seed:
		seed = n * k
	# TODO: Check if this is how to set seed with pymanopt
	np.random.seed(seed)
	# Generate instance of (n,k)-Grassmannian
	mfld = Grassmann(n, k)
	# List for collecting sampled points
	Xs = []
	# Begin rejection sampling
#	for _ in tqdm(range(n_samples)):
	for _ in range(n_samples):
		cond = False
		while not cond:
			X = mfld.random_point()
			dist = grass_dist(X, X_0)
			if dist <= rad:
				cond = True
				Xs.append(X)

	return Xs

def proportion_rejected_from_grassmann_ball(X_0, rad, n_samples):
	"""
	X_0 should be an orthogonal Stiefel matrix of shape (n, k).
	rad should be the Grassmann distance from X_0 used to
	determine acceptance or rejection in rejection sampling.
	n_samples is...well, the number of samples.
	"""
	n, k = X_0.shape
	# Generate instance of (n,k)-Grassmannian
	mfld = Grassmann(n, k)
	# Keep count of which points are NOT rejected
	n_kept = 0
	# Begin rejection sampling
	for _ in range(n_samples):
		X = mfld.random_point()
		dist = grass_dist(X, X_0)
		if dist <= rad:
			n_kept += 1
	return n_kept / n_samples

def sample_by_power_trans_dist_transform(X_0, p, n_samples):
	"""
	X_0 should be an orthogonal Stiefel matrix of shape (n, k).
	p should an an integer: the degree of the power transform
		of the distance.
	n_samples is what you think it is.
	"""
	n, k = X_0.shape
	# Cache maximum distance between two points on the
	# (n,k)-Grassmannian
	dist_max = np.pi / 2 * np.sqrt(k)
	# Generate instance of (n,k)-Grassmannian
	mfld = Grassmann(n, k)
	# Collect points
	Xs = []
#	for _ in tqdm(range(n_samples)):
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

def sample_by_perc_dist_transform(X_0, p, n_samples):
	"""
	X_0 should be an orthogonal Stiefel matrix of shape (n, k).
	p should an nonzero scalar between 0 and 1: the max percentage
		of the max Grassmann distance
	n_samples is what you think it is.
	"""
	n, k = X_0.shape
	# Cache maximum distance between two points on the
	# (n,k)-Grassmannian
	dist_max = np.pi / 2 * np.sqrt(k)
	# Generate instance of (n,k)-Grassmannian
	mfld = Grassmann(n, k)
	# Collect points
	Xs = []
#	for _ in tqdm(range(n_samples)):
	for _ in range(n_samples):
		# Sample point from uniform distribution
		X_pre = mfld.random_point()
		# Compute distance from center point
		dist = grass_dist(X_0, X_pre)
		# Compute proportion of dist_max
		prop = dist / dist_max
		# Compute scaling factor
		fac = prop * p
		# Compute logarithm
		vec = mfld.log(X_0, X_pre)
		# Compute new point
		X = mfld.exp(X_0, fac * vec)
		Xs.append(X)
	return Xs

def grassmann_metropolis_manopt(n, k, fun, prop_fun,
				n_iters=10000, X_0=None):
	mfld = Grassmann(n, k)
	# Random initialization point,
	# if X_0 is not specified
	if isinstance(X_0, type(None)):
		X_0 = mfld.random_point()
	f_0 = fun(X_0)
	X_logger = []
	f_logger = []
	accept_logger = []
	X = X_0.copy()
	f = f_0

	for j in tqdm(range(n_iters)):
		X_prop = prop_fun(X)
		f_prop = fun(X_prop)
		alpha = np.exp(f_prop - f)
		u = np.random.rand()
		f_logger.append(f_prop)
		if u <= alpha:
			X = X_prop
			f = f_prop
			accept_logger.append(True)
		else:
			accept_logger.append(False)
		X_logger.append(X.copy())

	return X_logger, f_logger, accept_logger

def grassmann_metropolis_atlas(X_0, fun, prop_fun,
				n_iters=10000):
	n, k = X_0.shape
	grass_ag = GrassmannAtlasGraph(n, k)
	### Ingest initial point
	U_0, chart_0 = grass_ag.ingest_spanning_matrix(X_0)
	f_0 = fun(U_0, chart_0)

	U = U_0.copy()
	chart = chart_0
	f = f_0

	U_logger = []
	chart_logger = []
	f_logger = []
	accept_logger = []

	for j in tqdm(range(n_iters)):
		U_prop, chart_prop = prop_fun(U, chart)
		f_prop = fun(U_prop, chart_prop)
		alpha = np.exp(f_prop - f)
		u = np.random.rand()
		f_logger.append(f_prop)
		if u <= alpha:
			U = U_prop
			chart = chart_prop
			f = f_prop
			accept_logger.append(True)
		else:
			accept_logger.append(False)
		U_logger.append(U.copy())
		chart_logger.append(chart)

	return U_logger, chart_logger, f_logger, accept_logger

def compute_frechet_mean(Xs):
	X_0 = Xs[0]
	n, k = X_0.shape
	mfld = Grassmann(n, k)

	@autograd(mfld)
	def cost(Y):
		dists = []
		for X in Xs:
			dists.append(mfld.dist(X, Y))
		return np.sum(dists)

	problem = Problem(mfld, cost)
	optimizer = SteepestDescent(verbosity=0)
	return optimizer.run(problem).point

def compute_frechet_mean_otra(Xs, eps=1e-6, alpha=0.1):
	N = len(Xs)
	X_0 = Xs[0]
	n, k = X_0.shape
	mfld = Grassmann(n, k)

	X_mean = np.mean(Xs, axis=0)
	X_curr, _ = np.linalg.qr(X_mean)
	grad_norm_prev = np.inf
	while grad_norm_prev > eps:
		logXs = []
		for X in Xs:
			logX = mfld.log(X_curr, X)
			logXs.append(logX)
		logX_mean = np.mean(logXs, axis=0)
		X_curr = mfld.exp(X_curr, alpha*logX_mean)
		grad_norm_prev = np.linalg.norm(logX_mean)
	return X_curr

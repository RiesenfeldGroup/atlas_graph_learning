import numpy as np
from tqdm import tqdm

n_pts = 10000
vals = [-1, 0, 1]
twopi = 2*np.pi

def k_from_theta_phi(theta, phi):
	sint = np.sin(theta)
	cost = np.cos(theta)
	sinp = np.sin(phi)
	cosp = np.cos(phi)
	def k(x, y):
		summand_a = cosp * (x*cost + y*sint)**2
		summand_b = sinp * (x*cost + y*sint)
		return summand_a + summand_b
	return k

def generate_data(n_pts=n_pts, seed=42,
		data_dir="data/klein_synthetic"):
	# Set random seed
	np.random.seed(seed)
	# Store angular parameters
	thetas = []
	phis = []
	# Store patches
	patches = []
	for _ in tqdm(range(n_pts)):
		# Generate angular parameters
		theta = np.pi * np.random.rand()
		phi = twopi * np.random.rand()
		# Generate patch
		k = k_from_theta_phi(theta, phi)
		patch = np.zeros((3, 3))
		for jx, x in enumerate(vals):
			for jy, y in enumerate(vals):
				patch[jx, jy] = k(x, y)
		# Store values
		thetas.append(theta)
		phis.append(phi)
		patches.append(patch)
	# Save stored values
	np.save(data_dir+"/thetas.npy", thetas)
	np.save(data_dir+"/phis.npy", phis)
	np.save(data_dir+"/patches.npy", patches)

generate_data()

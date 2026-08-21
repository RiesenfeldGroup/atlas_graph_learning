"""
Grassmann Frechet Mean Estimator Experiment Script
-------------------------------------------------
This script executes a battery of experiments comparing different implementations
of first-order Grassmannian primitives and their effect on the runtime of estimating the
online Frechet mean from a stream of samples.

Results (trajectories, runtime logs, and other data) are saved to disk.

Assumptions:
- Relies on an external module 'atlas_grassmann' providing all relevant manifold logic.
- Designed to be executed directly; not intended for import as a module.
"""

import os
from time import time

import numpy as np
from tqdm import tqdm

from atlas_grassmann import (
    liang_class,
    GiFEE_manopt,
    GiFEE_manopt_tru,
    GiFEE_manopt_ret,
    PseudoGiFEE_atlas,
    sample_by_power_trans_dist_transform,
    GrassmannAtlasGraph,
    grass_dist,
)

# Parameters p for geodesic power distribution
ps = [2, 3]
n_ps = len(ps)


def cum_sum_list(lizt):
    """Compute the cumulative sum from a list of numbers.

    Args:
        lizt (list of float): Input list.
    Returns:
        list of float: List of cumulative sum values.
    """
    n = len(lizt)
    summ = 0.0
    cum_list = []
    for j in range(n):
        summ += lizt[j]
        cum_list.append(summ)
    return cum_list


def random_point_with_seed(n, k, seed=386):
    """Generate a random n x k matrix with orthonormal rows (Grassmannian point), using a fixed seed.

    Replicates Pymanopt's random_point method for the Elliptope class, but with deterministic output.

    Args:
        n (int): Number of rows.
        k (int): Number of columns.
        seed (int, optional): Random seed for reproducibility. Default: 386.
    Returns:
        np.ndarray: n x k matrix with normalized rows.
    """
    np.random.seed(seed)
    X_pre = np.random.normal(size=(n, k))
    X = X_pre / np.linalg.norm(X_pre, axis=1)[:, np.newaxis]
    return X


def sparse_Qa_list_beacon_to_dict(Qa_list, beacon_list):
    """Convert a list of Qa matrices and associated beacon flags into a dict indexed by iteration.

    Args:
        Qa_list (list): List of Qa matrices.
        beacon_list (list of bool): Flags indicating relevant iterations.
    Returns:
        dict: Dict mapping relevant iterations to Qa matrices.
    """
    Qa_dict = {}
    Qa_dict[0] = Qa_list[0]
    ind = 1
    for j, beacon in enumerate(beacon_list):
        if j != 0:
            if beacon:
                Qa_dict[j] = Qa_list[ind]
                ind += 1
    return Qa_dict


class relative_min_dict:
    """Dictionary class that returns the value for the closest key <= queried key.

    Used for retrieving effective Qa matrices for each iteration.
    """

    def __init__(self, book):
        """Initialize with a dictionary `book`."""
        self.book = book
        self.keys = list(book.keys())
        self.keys.sort()

    def __getitem__(self, key):
        """Return value for `key`, or for largest key < `key` if missing."""
        try:
            return self.book[key]
        except KeyError:
            keys_lesser = [keyy for keyy in self.keys if keyy < key]
            key_eff = np.max(keys_lesser)
            return self.book[key_eff]


def GiFEE_experiment(n, k, p, n_iters=1000, seed=42, biased=False):
    """Run a Grassmann Frechet mean estimator experiment and log algorithm runtime/performance.

    Runs several algorithms and logs their trajectories and times for benchmarking.

    Args:
        n (int): Ambient dimension.
        k (int): Subspace dimension.
        p (float): Power parameter for geodesic scaling.
        n_iters (int, optional): Number of experiment iterations. Default: 1000.
        seed (int, optional): Random seed. Default: 42.
        biased (bool, optional): If True, start from a deterministic initial point.

    Returns:
        Tuple containing logs and runtimes for all methods.
    """
    np.random.seed(seed)
    # Initial point on the Grassmannian
    if biased:
        I_k = np.eye(k)
        X_0 = np.vstack([I_k, np.zeros((n - k, k))])
    else:
        X_0 = random_point_with_seed(n, k)
    # Initialize algorithm objects
    opca = liang_class(X_0)
    gifee = GiFEE_manopt(X_0)
    gifee_tru = GiFEE_manopt_tru(X_0)
    gifee_ret = GiFEE_manopt_ret(X_0)
    quasi = PseudoGiFEE_atlas(X_0)

    # Logs for updates and times
    opca_log = []
    gifee_log = []
    gifee_tru_log = []
    gifee_ret_log = []
    quasi_mat_log = []
    quasi_chart_log = []
    quasi_Qa_log = []
    beacon_log = []

    opca_times = []
    gifee_times = []
    gifee_tru_times = []
    gifee_ret_times = []
    quasi_times = []

    print("Sampling points...")
    Xs = sample_by_power_trans_dist_transform(X_0, p, n_iters)

    print("Performing experiment...")
    for j, X in tqdm(enumerate(Xs)):
        # Time each method per iteration
        ### oPCA by Oja's rule
        start = time()
        opca.observe_and_update(X)
        opca_times.append(time() - start)

        ### GiFEE implemented via Pymanopt
        start = time()
        gifee.observe_and_update(X)
        gifee_times.append(time() - start)

        ### GiFEE implemented as described in the Chakraborty paper
        start = time()
        gifee_tru.observe_and_update(X)
        gifee_tru_times.append(time() - start)

        ### GiFEE implemented via Pymanopt, using a retraction rather than
        ### the exponential map
        start = time()
        gifee_ret.observe_and_update(X)
        gifee_ret_times.append(time() - start)

        ### GiFEE implemented on an instance of our atlas class
        start = time()
        quasi.observe_and_update(X)
        quasi_times.append(time() - start)

        # Log state after update
        opca_log.append(opca.U.copy())
        gifee_log.append(gifee.U.copy())
        gifee_tru_log.append(gifee_tru.U.copy())
        gifee_ret_log.append(gifee_ret.U.copy())
        quasi_mat_log.append(quasi.U.copy())
        quasi_chart_log.append(quasi.chart)
        beacon_log.append(quasi.beacon)
        if quasi.beacon or (j == 0):
            quasi_Qa_log.append(quasi.Qa.copy())

    return (
        X_0,
        Xs,
        gifee_log,
        quasi_mat_log,
        quasi_chart_log,
        gifee_times,
        quasi_times,
        quasi_Qa_log,
        beacon_log,
        gifee_tru_log,
        gifee_tru_times,
        gifee_ret_log,
        gifee_ret_times,
        opca_log,
        opca_times,
    )


def generate_data(n, k, ps, n_iters=1000, seed=42, data_dir="grassmann_data"):
    """Run, log, and save several experiments across a list of powers `ps`.

    For each value in `ps`, runs GiFEE_experiment and saves all relevant outputs to disk.

    Args:
        n (int): Ambient dimension.
        k (int): Subspace dimension.
        ps (list of float): List of experiment powers.
        n_iters (int, optional): Number of iterations per experiment.
        seed (int, optional): Random seed. Default: 42.
        data_dir (str, optional): Output directory for .npy result files.
    """
    atlas_graph = GrassmannAtlasGraph(n, k)
    prefix = data_dir + "/" + "-".join([str(item) for item in [n, k]])
    for j, p in enumerate(ps):
        print("p = " + str(p))
        exp_output = GiFEE_experiment(n, k, p, n_iters=n_iters, seed=seed)
        (
            X_0,
            Xs,
            gifee_log,
            quasi_mat_log,
            quasi_chart_log,
            gifee_times,
            quasi_times,
            quasi_Qa_log,
            beacon_log,
            gifee_tru_log,
            gifee_tru_times,
            gifee_ret_log,
            gifee_ret_times,
            opca_log,
            opca_times,
        ) = exp_output

        Qa_dict = sparse_Qa_list_beacon_to_dict(quasi_Qa_log, beacon_log)
        Qa_mindict = relative_min_dict(Qa_dict)

        # Compute cumulative times
        opca_cum = cum_sum_list(opca_times)
        gifee_cum = cum_sum_list(gifee_times)
        gifee_tru_cum = cum_sum_list(gifee_tru_times)
        gifee_ret_cum = cum_sum_list(gifee_ret_times)
        quasi_cum = cum_sum_list(quasi_times)

        # Reconstruct effective points
        quasi_eff_log = []
        for jj, (mat, chart) in enumerate(zip(quasi_mat_log, quasi_chart_log)):
            Qa = Qa_mindict[jj]
            spanner_pre = atlas_graph.chart_coords_to_spanning_matrix(mat, chart)
            quasi_eff_log.append(Qa @ spanner_pre)

        # Compute Grassmann distances to initial point
        opca_dists = [grass_dist(mat, X_0) for mat in opca_log]
        gifee_dists = [grass_dist(mat, X_0) for mat in gifee_log]
        gifee_tru_dists = [grass_dist(mat, X_0) for mat in gifee_tru_log]
        gifee_ret_dists = [grass_dist(mat, X_0) for mat in gifee_ret_log]
        quasi_dists = [grass_dist(mat, X_0) for mat in quasi_eff_log]

        # Save all experimental logs/results
        prefix_extra = prefix + str(j) + "_"
        np.save(prefix_extra + "Xs.npy", Xs)
        np.save(prefix_extra + "gifee_log", gifee_log)
        np.save(prefix_extra + "quasi_mat_log", quasi_mat_log)
        np.save(prefix_extra + "quasi_chart_log", quasi_chart_log)
        np.save(prefix_extra + "gifee_times", gifee_times)
        np.save(prefix_extra + "quasi_times", quasi_times)
        np.save(prefix_extra + "gifee_cum", gifee_cum)
        np.save(prefix_extra + "quasi_cum", quasi_cum)
        np.save(prefix_extra + "quasi_eff_log", quasi_eff_log)
        np.save(prefix_extra + "gifee_dists", gifee_dists)
        np.save(prefix_extra + "quasi_dists", quasi_dists)
        np.save(prefix_extra + "quasi_Qa_log", quasi_Qa_log)
        np.save(prefix_extra + "beacon_log", beacon_log)
        np.save(prefix_extra + "gifee_tru_log", gifee_tru_log)
        np.save(prefix_extra + "gifee_tru_times", gifee_tru_times)
        np.save(prefix_extra + "gifee_tru_cum", gifee_tru_cum)
        np.save(prefix_extra + "gifee_tru_dists", gifee_tru_dists)
        np.save(prefix_extra + "gifee_ret_dists", gifee_ret_dists)
        np.save(prefix_extra + "gifee_ret_log", gifee_ret_log)
        np.save(prefix_extra + "gifee_ret_cum", gifee_ret_cum)
        np.save(prefix_extra + "opca_dists", opca_dists)
        np.save(prefix_extra + "opca_log", opca_log)
        np.save(prefix_extra + "opca_cum", opca_cum)


# --- MAIN EXECUTION BLOCK ---
# Run sets of experiments for various (n, k), powers ps
# Output will be stored in specified data directory
#
# Guarded so that `import grassmann_experiments_data` does not run the whole
# battery. Without the guard, importing the module for one of its helpers --
# which the tutorial notebooks and any test would do -- silently reruns all
# three configurations and overwrites every file in `grassmann_data`. Running
# the script directly is unaffected.

if __name__ == "__main__":
    data_dir = "grassmann_data"
    if not os.path.isdir(data_dir):
        os.makedirs(data_dir)

    generate_data(30, 5, ps)
    generate_data(100, 5, ps)
    generate_data(300, 10, ps)

import os
from time import time
import numpy as np
from tqdm import tqdm

from atlas_grassmann import *

# Delete pre-existing files
#data_dirs = ["grassmann_data_new", "grassmann_data_newer", "grassmann_data_pairwise"]
#for data_dir in data_dirs:
#    for filename in os.listdir(data_dir):
#        os.remove(data_dir + "/" + filename)

#ps = [1, 5, 10, 30, 70, 100]
#ps = [5, 10, 30]
#ps = [2]
ps = [2, 3, 5, 7]
n_ps = len(ps)

def cum_sum_list(lizt):
    n = len(lizt)
    summ = 0.0
    cum_list = []
    for j in range(n):
        summ += lizt[j]
        cum_list.append(summ)
    return cum_list

def random_point_with_seed(n, k, seed=386):
    """
    Re-implements the Pymanopt random_point method for the
    Elliptope class in such a way that fixes the random seed.
    Code is taken as close to verbatim from the original
    Pymanopt code as possible.
    """
    # Set random seed
    np.random.seed(seed)
    # Randomly sample point for normalizing rows
    X_pre = np.random.normal(size=(n, k))
    # Normalize rows
    X = X_pre / np.linalg.norm(X_pre, axis=1)[:, np.newaxis]

    return X

def sparse_Qa_list_beacon_to_dict(Qa_list, beacon_list):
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
    def __init__(self, book):
        self.book = book
        self.keys = list(book.keys())
        self.keys.sort()

    def __getitem__(self, key):
        try:
            return self.book[key]
        except KeyError:
            keys_lesser = [keyy for keyy in self.keys if keyy < key]
            key_eff = np.max(keys_lesser)
            return self.book[key_eff]

def GiFEE_experiment_new(n, k, p, n_iters=1000,
                         seed=42, biased=False):
    # Set random seed
    np.random.seed(seed)
    # Get initial point
    if biased:
        I_k = np.eye(k)
        X_0 = np.vstack([I_k, np.zeros((n-k, k))])
    else:
        X_0 = random_point_with_seed(n, k)
    # Initialize GiFEE and quasi-GiFEE class
    opca = liang_class(X_0)
    gifee = GiFEE_manopt(X_0)
    gifee_tru = GiFEE_manopt_tru(X_0)
    gifee_ret = GiFEE_manopt_ret(X_0)
    quasi = PseudoGiFEE_atlas(X_0)
    
    # Create logs for updates
    Xs = []
    opca_log = []
    gifee_log = []
    gifee_tru_log = []
    gifee_ret_log = []
    quasi_mat_log = []
    quasi_chart_log = []
    quasi_Qa_log = []
    beacon_log = []

    # Create logs for runtimes
    opca_times = []
    gifee_times = []
    gifee_tru_times = []
    gifee_ret_times = []
    quasi_times = []
    
    # Sample points
    print("Sampling points...")
    Xs = sample_by_power_trans_dist_transform(X_0, p, n_iters)
    
    # Perform experiment
    print("Performing experiment...")
    for j, X in tqdm(enumerate(Xs)):
        # Do one iteration
        start = time()
        opca.observe_and_update(X)
        opca_times.append(time() - start)

        start = time()
        gifee.observe_and_update(X)
        gifee_times.append(time() - start)

        start = time()
        gifee_tru.observe_and_update(X)
        gifee_tru_times.append(time() - start)

        start = time()
        gifee_ret.observe_and_update(X)
        gifee_ret_times.append(time() - start)

        start = time()
        quasi.observe_and_update(X)
        quasi_times.append(time() - start)

        # Log updates
        opca_log.append(opca.U.copy())
        gifee_log.append(gifee.U.copy())
        gifee_tru_log.append(gifee_tru.U.copy())
        gifee_ret_log.append(gifee_ret.U.copy())
        quasi_mat_log.append(quasi.U.copy())
        quasi_chart_log.append(quasi.chart)
        beacon_log.append(quasi.beacon)
        if quasi.beacon or (j == 0):
            quasi_Qa_log.append(quasi.Qa.copy())
    
    return X_0, Xs, gifee_log, quasi_mat_log, quasi_chart_log, gifee_times, quasi_times, quasi_Qa_log, beacon_log, gifee_tru_log, gifee_tru_times, gifee_ret_log, gifee_ret_times, opca_log, opca_times

def generate_data_new(n, k, ps, n_iters=1000,
                          seed=42,
                          data_dir="grassmann_data_new"):
    # Atlas-graph for intermediate computations
    atlas_graph = GrassmannAtlasGraph(n, k)
    # Starting point for intermediate computations
    #X_0 = np.vstack([np.eye(k), np.zeros((n-k, k))])
    # Prefix for saving files
    prefix = data_dir + "/" + "-".join([str(item) for item in [n, k]])
    for j, p in enumerate(ps):
        print("p = "+str(p))
        # Perform experiment
        exp_output = GiFEE_experiment_new(n, k, p, n_iters=n_iters, seed=seed)
        X_0, Xs, gifee_log, quasi_mat_log, quasi_chart_log, gifee_times, quasi_times, quasi_Qa_log, beacon_log, gifee_tru_log, gifee_tru_times, gifee_ret_log, gifee_ret_times, opca_log, opca_times = exp_output

        Qa_dict = sparse_Qa_list_beacon_to_dict(quasi_Qa_log, beacon_log)
        Qa_mindict = relative_min_dict(Qa_dict)

        opca_cum = cum_sum_list(opca_times)
        gifee_cum = cum_sum_list(gifee_times)
        gifee_tru_cum = cum_sum_list(gifee_tru_times)
        gifee_ret_cum = cum_sum_list(gifee_ret_times)
        quasi_cum = cum_sum_list(quasi_times)
        # Compute effective point from atlas-graph implementation
        quasi_eff_log = []
        for jj, toople in enumerate(zip(quasi_mat_log, quasi_chart_log)):
            mat, chart = toople
            Qa = Qa_mindict[jj]
            spanner_pre = atlas_graph.chart_coords_to_spanning_matrix(mat, chart)
            quasi_eff_log.append(Qa @ spanner_pre)
            #quasi_eff_log.append(atlas_graph.chart_coords_to_spanning_matrix(mat, chart))
    
        # Compute distances for both experiments
        opca_dists = [grass_dist(mat, X_0) for mat in opca_log]
        gifee_dists = [grass_dist(mat, X_0) for mat in gifee_log]
        gifee_tru_dists = [grass_dist(mat, X_0) for mat in gifee_tru_log]
        gifee_ret_dists = [grass_dist(mat, X_0) for mat in gifee_ret_log]
        quasi_dists = [grass_dist(mat, X_0) for mat in quasi_eff_log]

        # Save data from experiment
        prefix_extra = prefix + str(j) + "_"
        np.save(prefix_extra+"Xs.npy", Xs)
        np.save(prefix_extra+"gifee_log", gifee_log)
        np.save(prefix_extra+"quasi_mat_log", quasi_mat_log)
        np.save(prefix_extra+"quasi_chart_log", quasi_chart_log)
        np.save(prefix_extra+"gifee_times", gifee_times)
        np.save(prefix_extra+"quasi_times", quasi_times)
        np.save(prefix_extra+"gifee_cum", gifee_cum)
        np.save(prefix_extra+"quasi_cum", quasi_cum)
        np.save(prefix_extra+"quasi_eff_log", quasi_eff_log)
        np.save(prefix_extra+"gifee_dists", gifee_dists)
        np.save(prefix_extra+"quasi_dists", quasi_dists)
        np.save(prefix_extra+"quasi_Qa_log", quasi_Qa_log)
        np.save(prefix_extra+"beacon_log", beacon_log)
        np.save(prefix_extra+"gifee_tru_log", gifee_tru_log)
        np.save(prefix_extra+"gifee_tru_times", gifee_tru_times)
        np.save(prefix_extra+"gifee_tru_cum", gifee_tru_cum)
        np.save(prefix_extra+"gifee_tru_dists", gifee_tru_dists)
        np.save(prefix_extra+"gifee_ret_dists", gifee_ret_dists)
        np.save(prefix_extra+"gifee_ret_log", gifee_ret_log)
        np.save(prefix_extra+"gifee_ret_cum", gifee_ret_cum)
        np.save(prefix_extra+"opca_dists", opca_dists)
        np.save(prefix_extra+"opca_log", opca_log)
        np.save(prefix_extra+"opca_cum", opca_cum)

def GiFEE_experiment_newer(n, k, p, n_iters=100,
                         seed=42, biased=False):
    # Set random seed
    np.random.seed(seed)
    # Get initial point
    if biased:
        I_k = np.eye(k)
        X_0 = np.vstack([I_k, np.zeros((n-k, k))])
    else:
        X_0 = random_point_with_seed(n, k)
    # Initialize GiFEE, MANOPT, and ATLAS-GRAPH classes
    opca = liang_class(X_0)
    gifee = GiFEE_manopt(X_0)
    gifee_tru = GiFEE_manopt_tru(X_0)
    gifee_ret = GiFEE_manopt_ret(X_0)
    quasi = PseudoGiFEE_atlas(X_0)

    # Create logs for updates
    opca_log = []
    gifee_log = []
    gifee_tru_log = []
    gifee_ret_log = []
    quasi_mat_log = []
    quasi_chart_log = []
    quasi_Qa_log = []
    beacon_log = []
    X_mean_log = []

    # Create logs for runtimes
    opca_times = []
    gifee_times = []
    gifee_tru_times = []
    gifee_ret_times = []
    quasi_times = []

    # Sample points
    print("Sampling points...")
    Xs = sample_by_power_trans_dist_transform(X_0, p, n_iters)

    # Perform experiment
    print("Performing experiment...")
    for j, X in tqdm(enumerate(Xs)):
        # Do one iteration
        start = time()
        opca.observe_and_update(X)
        opca_times.append(time() - start)

        start = time()
        gifee.observe_and_update(X)
        gifee_times.append(time() - start)

        start = time()
        gifee_tru.observe_and_update(X)
        gifee_tru_times.append(time() - start)

        start = time()
        gifee_ret.observe_and_update(X)
        gifee_ret_times.append(time() - start)

        start = time()
        quasi.observe_and_update(X)
        quasi_times.append(time() - start)

        # Compute Frechet mean
        X_mean = compute_frechet_mean_otra(Xs)

        # Log updates
        opca_log.append(opca.U.copy())
        gifee_log.append(gifee.U.copy())
        gifee_tru_log.append(gifee_tru.U.copy())
        gifee_ret_log.append(gifee_ret.U.copy())
        quasi_mat_log.append(quasi.U.copy())
        quasi_chart_log.append(quasi.chart)
        beacon_log.append(quasi.beacon)
        X_mean_log.append(X_mean.copy())
        if quasi.beacon or (j == 0):
            quasi_Qa_log.append(quasi.Qa.copy())

    return X_0, Xs, gifee_log, gifee_tru_log, gifee_ret_log, quasi_mat_log, quasi_chart_log, quasi_Qa_log, beacon_log, X_mean_log, gifee_times, gifee_tru_times, gifee_ret_times, quasi_times, opca_log, opca_times

def generate_data_newer(n, k, rads, n_iters=100,
                         seed=42,
                         data_dir="grassmann_data_newer"):
    # Atlas-graph for intermediate computations
    atlas_graph = GrassmannAtlasGraph(n, k)
    prefix = data_dir + "/" + "-".join([str(item) for item in [n, k]])
    for j, p in enumerate(ps):
        print("p = "+str(p))
        # Perform experiment
        exp_output = GiFEE_experiment_newer(n, k, p, n_iters=n_iters, seed=seed)
        X_0, Xs, gifee_log, gifee_tru_log, gifee_ret_log, quasi_mat_log, quasi_chart_log, quasi_Qa_log, beacon_log, X_mean_log, gifee_times, gifee_tru_times, gifee_ret_times, quasi_times, opca_log, opca_times = exp_output

        Qa_dict = sparse_Qa_list_beacon_to_dict(quasi_Qa_log, beacon_log)
        Qa_mindict = relative_min_dict(Qa_dict)

        # Compute cumulative times
        opca_cum = cum_sum_list(opca_times)
        gifee_cum = cum_sum_list(gifee_times)
        gifee_tru_cum = cum_sum_list(gifee_tru_times)
        gifee_ret_cum = cum_sum_list(gifee_ret_times)
        quasi_cum = cum_sum_list(quasi_times)
        # Compute effective point from atlas-graph implementation
        quasi_eff_log = []
        for jj, toople in enumerate(zip(quasi_mat_log, quasi_chart_log)):
            mat, chart = toople
            Qa = Qa_mindict[jj]
            spanner_pre = atlas_graph.chart_coords_to_spanning_matrix(mat, chart)
            quasi_eff_log.append(Qa @ spanner_pre)
        # Compute distances
        opca_dists = [grass_dist(mat, X_mean) for mat, X_mean in zip(opca_log, X_mean_log)]
        gifee_dists = [grass_dist(mat, X_mean) for mat, X_mean in zip(gifee_log, X_mean_log)]
        gifee_tru_dists = [grass_dist(mat, X_mean) for mat, X_mean in zip(gifee_tru_log, X_mean_log)]
        gifee_ret_dists = [grass_dist(mat, X_mean) for mat, X_mean in zip(gifee_ret_log, X_mean_log)]
        quasi_dists = [grass_dist(mat, X_mean) for mat, X_mean in zip(quasi_eff_log, X_mean_log)]
        # Save data
        prefix_extra = prefix + str(j) + "_"
        np.save(prefix_extra+"gifee_dists_empirical", gifee_dists)
        np.save(prefix_extra+"gifee_tru_dists_empirical", gifee_tru_dists)
        np.save(prefix_extra+"gifee_ret_dists_empirical", gifee_ret_dists)
        np.save(prefix_extra+"quasi_dists_empirical", quasi_dists)
        np.save(prefix_extra+"gifee_cum_empirical", gifee_cum)
        np.save(prefix_extra+"gifee_tru_cum_empirical", gifee_tru_cum)
        np.save(prefix_extra+"gifee_ret_cum_empirical", gifee_ret_cum)
        np.save(prefix_extra+"quasi_cum_empirical", quasi_cum)
        np.save(prefix_extra+"opca_dists_empirical", opca_dists)
        np.save(prefix_extra+"opca_cum_empirical", opca_cum)

def generate_data_pairwise(n, k, ps, n_iters=1000,
                          seed=42,
                          data_dir="grassmann_data_pairwise"):
    # Atlas-graph for intermediate computations
    atlas_graph = GrassmannAtlasGraph(n, k)
    # Starting point for intermediate computations
    #X_0 = np.vstack([np.eye(k), np.zeros((n-k, k))])
    # Prefix for saving files
    prefix = data_dir + "/" + "-".join([str(item) for item in [n, k]])
    for j, p in enumerate(ps):
        print("p = "+str(p))
        # Perform experiment
        exp_output = GiFEE_experiment_new(n, k, p, n_iters=n_iters, seed=seed)
        X_0, Xs, gifee_log, quasi_mat_log, quasi_chart_log, gifee_times, quasi_times, quasi_Qa_log, beacon_log, gifee_tru_log, gifee_tru_times, gifee_ret_log, gifee_ret_times = exp_output

        Qa_dict = sparse_Qa_list_beacon_to_dict(quasi_Qa_log, beacon_log)
        Qa_mindict = relative_min_dict(Qa_dict)

        gifee_cum = cum_sum_list(gifee_times)
        gifee_tru_cum = cum_sum_list(gifee_tru_times)
        gifee_ret_cum = cum_sum_list(gifee_ret_times)
        quasi_cum = cum_sum_list(quasi_times)
        # Compute effective point from atlas-graph implementation
        quasi_eff_log = []
        for jj, toople in enumerate(zip(quasi_mat_log, quasi_chart_log)):
            mat, chart = toople
            Qa = Qa_mindict[jj]
            spanner_pre = atlas_graph.chart_coords_to_spanning_matrix(mat, chart)
            quasi_eff_log.append(Qa @ spanner_pre)
    
        # Compute pairwise distances between implementations
        mat_logs = [gifee_log, gifee_tru_log, gifee_ret_log, quasi_eff_log]
        pairwise_dists = {}
        for jj, mat_log_j in enumerate(mat_logs):
            for kk, mat_log_k in enumerate(mat_logs):
                if kk > jj:
                    pairwise_dists[(jj, kk)] = [grass_dist(mat_j, mat_k) for mat_j, mat_k in zip(mat_log_j, mat_log_k)]

        # Save data from experiment
        prefix_extra = prefix + str(j) + "_"
        for jj in range(len(mat_logs)):
            for kk in range(len(mat_logs)):
                if kk > jj:
                    np.save(prefix_extra+"pairwise_"+str(jj)+"-"+str(kk), pairwise_dists[(jj, kk)])

# Experiments involving geodesic power scaling
#generate_data_new(10, 2, ps)
#generate_data_new(30, 5, ps)
#generate_data_new(100, 5, ps)
#generate_data_new(100, 10, ps)
#generate_data_new(300, 5, ps)
#generate_data_new(300, 10, ps)
generate_data_new(1000, 5, ps)
generate_data_new(1000, 10, ps)
#generate_data_newer(10, 2, ps)
#generate_data_newer(30, 5, ps)
#generate_data_newer(100, 5, ps)
#generate_data_newer(100, 10, ps)
#generate_data_newer(300, 5, ps)
#generate_data_newer(300, 10, ps)
generate_data_newer(1000, 5, ps)
generate_data_newer(1000, 10, ps)

"""
generate_data_pairwise(10, 2, ps)
generate_data_pairwise(30, 5, ps)
generate_data_pairwise(100, 5, ps)
generate_data_pairwise(100, 10, ps)
generate_data_pairwise(300, 5, ps)
generate_data_pairwise(300, 10, ps)
generate_data_pairwise(1000, 5, ps)
generate_data_pairwise(1000, 10, ps)
"""

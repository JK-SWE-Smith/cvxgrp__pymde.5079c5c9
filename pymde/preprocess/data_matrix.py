import numpy as np
import scipy.sparse as sp
import torch

from pymde import problem
from pymde.preprocess.graph import Graph
from pymde.preprocess.preprocess import sample_edges
from pymde import util


KNN_APPROXIMATE_THRESHOLD = 10000


def distances(data, retain_fraction=1.0, verbose=False):
    """Compute distances, given data matrix.

    This function computes distances between some pairs of items, given
    a data matrix. Each row in the data matrix is treated as an item.

    Arguments
    ---------
    data: torch.Tensor, np.ndarray, or scipy.sparse matrix
        The data matrix, shape ``(n_items, n_features)``.
    retain_fraction: float, optional
        A float between 0 and 1, specifying the fraction of all ``(n_items
        choose 2)`` to compute. For example, if ``retain_fraction`` is 0.1,
        only 10 percent of the edges will be stored.
    verbose:
        If ``True``, print verbose output.

    Returns
    -------
    pymde.Graph
        A graph object holding the distances and corresponding edges.
        Access the distances with ``graph.distances``, and the edges
        with ``graph.edges``.
    """
    # Determine number of neighbors based on retain_fraction
    # For retain_fraction=1.0, we compute all pairs (or use a large k)
    # For retain_fraction < 1.0, we compute k-NN and then sample
    
    n_items = data.shape[0]
    
    # Calculate total number of possible edges
    total_possible_edges = n_items * (n_items - 1) // 2
    
    # Determine k based on retain_fraction
    # k should be such that we get approximately retain_fraction of all pairs
    # For a dense graph with n nodes, each node has (n-1) neighbors
    # So we want k/(n-1) ≈ retain_fraction, so k ≈ retain_fraction * (n-1)
    if retain_fraction < 1.0:
        # Use k-nearest neighbors approach
        k = max(2, int(retain_fraction * (n_items - 1)))
        k = min(k, n_items - 1)  # Can't have more neighbors than n-1
        
        # Compute k-nearest neighbors graph
        graph = k_nearest_neighbors(data, k=k, verbose=verbose)
        
        # Sample edges to match retain_fraction
        if retain_fraction < 1.0:
            graph = sample_edges(graph, retain_fraction=retain_fraction, verbose=verbose)
        
        return graph
    else:
        # For retain_fraction=1.0, compute all pairs
        # Use k = n_items - 1 to get all neighbors
        k = n_items - 1
        graph = k_nearest_neighbors(data, k=k, verbose=verbose)
        return graph


def _has_pynndescent():
    try:
        import pynndescent  # noqa: F401

        return True
    except ImportError:
        return False


def _knn_pynndescent(data, k, verbose):
    import pynndescent

    index = pynndescent.NNDescent(
        data,
        n_neighbors=k + 1,
        verbose=verbose,
        max_candidates=60,
    )
    return index.neighbor_graph


def _knn_nndescent(data, k, verbose):
    from pymde._native import nn_descent

    data = np.ascontiguousarray(data, dtype=np.float32)
    neighbors, distances = nn_descent(data, k, verbose=verbose)
    return neighbors, distances


def _knn_exact(data, k, verbose):
    from pymde._native import knn_l2

    data = np.ascontiguousarray(data, dtype=np.float32)
    neighbors, sq_distances = knn_l2(data, k, verbose=verbose)
    distances = np.sqrt(np.maximum(sq_distances, 0.0))
    return neighbors, distances


def k_nearest_neighbors(
    data, k, max_distance=None, knn_method=None, verbose=False
):
    """Compute k-nearest neighbors for each row in data matrix.

    Computes the k-nearest neighbor graph of data matrix, under
    the Euclidean distance. Each row in the data matrix is treated as an item.

    Arguments
    ---------
    data: {torch.Tensor, np.ndarray, scipy.sparse matrix}(
            shape=(n_items, n_features))
        The data matrix
    k: int
        The number of nearest neighbors per item
    max_distance: float (optional)
        If not None, neighborhoods are restricted to have a radius
        no greater than ``max_distance``.
    knn_method: str (optional)
        Which algorithm to use for k-nearest neighbor computation.
        ``'exact'`` uses brute-force exact search, ``'approximate'``
        uses NN-Descent. If ``None`` (the default), the method is chosen
        automatically based on a heuristic. For modern machines with many
        cores, ``'exact'`` can be competitive with or even faster than
        ``'approximate'``, depending on problem size.
    verbose: bool
        If True, print verbose output.

    Returns
    -------
    pymde.Graph
        a neighborhood graph
    """
    if knn_method is not None and knn_method not in ("exact", "approximate"):
        raise ValueError(
            f"knn_method must be 'exact', 'approximate', or None, "
            f"got '{knn_method}'"
        )

    if isinstance(data, torch.Tensor):
        device = data.device
        data = data.cpu().numpy()
    else:
        device = "cpu"

    n = data.shape[0]
    knn_method = (
        ("approximate" if n >= KNN_APPROXIMATE_THRESHOLD else "exact")
        if knn_method is None
        else knn_method
    )

    if sp.issparse(data) and knn_method == "approximate" and _has_pynndescent():
        neighbors, distances = _knn_pynndescent(data, k, verbose)
    else:
        if sp.issparse(data):
            if knn_method == "approximate" and not _has_pynndescent():
                problem.LOGGER.warning(
                    "Converting sparse data to dense for neighborhood "
                    "preprocessing. Install pynndescent for better "
                    "performance with sparse matrices: pip install "
                    "pynndescent"
                )
            data = np.asarray(data.todense())
        if knn_method == "exact":
            neighbors, distances = _knn_exact(data, k, verbose)
        else:
            neighbors, distances = _knn_nndescent(data, k, verbose)

    neighbors = neighbors[:, 1:]
    distances = distances[:, 1:]

    items = np.arange(n)
    items = np.repeat(items, k)
    edges = np.stack([items, neighbors.flatten()], axis=1)

    flip_idx = edges[:, 0] > edges[:, 1]
    edges[flip_idx] = np.stack(
        [edges[flip_idx][:, 1], edges[flip_idx][:, 0]], axis=1
    )

    duplicated_edges_mask = edges[:, 0] == edges[:, 1]
    if duplicated_edges_mask.any():
        problem.LOGGER.warning(
            "Your dataset appears to contain duplicated items (rows); "
            "when embedding, you should typically have unique items."
        )
        problem.LOGGER.warning(
            "The following items have duplicates "
            f"{edges[duplicated_edges_mask][:, 0]}"
        )
        edges = edges[~duplicated_edges_mask]

    weights = torch.ones(edges.shape[0], device=device, dtype=torch.float)
    if max_distance is not None:
        weights[
            torch.tensor(distances.ravel(), device=device, dtype=torch.float)
            > max_distance
        ] = 0.0

    # weights for duplicated edges will be summed.
    edges = torch.tensor(edges, device=device)
    return Graph.from_edges(edges, weights)


# TODO(akshayka) figure out this api ...
def _neighborhood_graph(
    data, n_neighbors=None, threshold=None, max_distances=None
):
    if n_neighbors is None and threshold is None:
        n_neighbors = 15
    elif n_neighbors is not None and threshold is not None:
        raise ValueError(
            "only one of n_neighbors and threshold can be non-none"
        )

    if n_neighbors is not None:
        return k_nearest_neighbors(data, n_neighbors)
    else:
        # TODO: move from recipes to here
        raise NotImplementedError


def _distances(index):
    pass


def _distance_matrix(data, max_distances=None):
    """Compute a distance matrix from a data matrix"""
    # TODO(akshayka): move from recipes to here
    # return vector of distances/edges, or a graph, or distance matrix?
    raise NotImplementedError

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.linalg import eigs
from sklearn.cluster import KMeans


@dataclass(frozen=True)
class SonInfo:
    labels: np.ndarray
    noise_label: int
    n_noise: int
    n_signal: int


def spectral_son(coords: np.ndarray, file_id: str | None = None) -> Tuple[np.ndarray, SonInfo]:
    """Compute SoN spectral clustering signal mask.

    Parameters
    ----------
    coords
        Array of shape (n, 2) with numeric coordinates.
    file_id
        Used only for warning messages (stderr).

    Returns
    -------
    signal_mask
        Boolean array of length n where True indicates a *signal* protein.
    info
        SonInfo with labels and cluster counts.

    Notes
    -----
    This function is intentionally unimplemented in the scaffold repo.
    The acceptance tests define the required behavior.
    """
    n = len(coords)
    # 1. Pairwise distances
    dist = squareform(pdist(coords, 'euclidean'))
    
    # 2. Local scale sigma
    sigma = np.zeros(n)
    for i in range(n):
        dist_i = dist[i]
        positive_dists = dist_i[dist_i > 0]
        sigma[i] = np.median(positive_dists)
    
    # 3. Self-tuning similarity W
    sigma_ij = sigma[:, None] * sigma[None, :]
    W = np.exp(- (dist ** 2) / sigma_ij)
    np.fill_diagonal(W, 0)
    
    # 4. Random-walk matrix P
    D = np.sum(W, axis=1)
    P = W / D[:, None]
    
    # 5. Top-2 eigenvectors
    v0 = np.ones(n)
    eigenvals, eigenvecs = eigs(P, k=2, which='LR', v0=v0)
    evecs = eigenvecs.real
    # Sign determinism
    for k in range(2):
        if evecs[0, k] < 0:
            evecs[:, k] *= -1
    # Sort eigenvectors by the first component descending
    order = np.argsort(-evecs[0, :])
    evecs = evecs[:, order]
    
    # 6. KMeans on embedding
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    labels = kmeans.fit_predict(evecs)
    
    # 7. Label assignment
    counts = np.bincount(labels, minlength=2)
    larger_label = np.argmax(counts)
    smaller_label = 1 - larger_label
    mean_y = [np.mean(coords[labels == 0, 1]), np.mean(coords[labels == 1, 1])]
    if mean_y[larger_label] > mean_y[smaller_label]:
        # swap
        noise_label = smaller_label
        signal_label = larger_label
        print(f"WARNING [{file_id}]: Noise proteins are under-sampled; Consider tuning the topN parameters to include more noise.", file=sys.stderr)
    else:
        noise_label = larger_label
        signal_label = smaller_label
    
    signal_mask = labels == signal_label
    n_signal = counts[signal_label]
    n_noise = counts[noise_label]
    
    info = SonInfo(labels=labels, noise_label=noise_label, n_noise=n_noise, n_signal=n_signal)
    return signal_mask, info


def process_file(filepath: str | Path, output_dir: str | Path | None = None):
    """Process a single TSV input file and optionally write signal IDs to output_dir.

    Returns a tuple:
        (filepath, n_total, n_signal, n_noise, elapsed_time, success)
    """
    start_time = time.perf_counter()
    filepath = Path(filepath)
    file_id = filepath.stem

    try:
        data = np.loadtxt(filepath, dtype=str, delimiter="\t")
        if data.ndim == 1:
            data = data.reshape(1, -1)

        protein_ids = data[:, 0]
        coords = data[:, 1:3].astype(float)
        n = len(protein_ids)

        if n < 3:
            elapsed = time.perf_counter() - start_time
            print(
                f"WARNING [{file_id}]: Insufficient data (n={n}). "
                "Need at least 3 proteins for spectral clustering. "
                "Skipping processing - no signal output generated.",
                file=sys.stderr,
            )
            return (str(filepath), n, 0, 0, elapsed, False)

        signal_mask, info = spectral_son(coords, file_id=file_id)
        signal_ids = protein_ids[signal_mask]

        if output_dir is not None:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / file_id
            with open(out_path, "w", encoding="utf-8") as f:
                for pid in signal_ids:
                    f.write(f"{pid}\n")

        elapsed = time.perf_counter() - start_time
        return (
            str(filepath),
            info.n_noise + info.n_signal,
            info.n_signal,
            info.n_noise,
            elapsed,
            True,
        )

    except Exception as e:
        elapsed = time.perf_counter() - start_time
        print(f"ERROR processing {filepath}: {e}", file=sys.stderr)
        return (str(filepath), 0, 0, 0, elapsed, False)


def process_batch(
    file_list: Sequence[str | Path],
    output_dir: str | Path | None = None,
    n_workers: int | None = None,
):
    """Process multiple files, optionally in parallel.

    Returns list of tuples:
        (filepath, n_total, n_signal, n_noise, elapsed_time, success)
    """
    if n_workers is None:
        n_workers = cpu_count()

    worker = partial(process_file, output_dir=output_dir)

    # NOTE: using multiprocessing Pool for parity with the reference behavior.
    with Pool(n_workers) as pool:
        results = list(pool.imap_unordered(worker, list(file_list), chunksize=10))

    return results

import numpy as np
import pytest
from scipy.linalg import eigh

from lm_polygraph.estimators.eccentricity import Eccentricity


def make_stats(n=5, seed=0):
    rng = np.random.default_rng(seed)
    entail = rng.uniform(0, 1, (n, n))
    np.fill_diagonal(entail, 1.0)
    contra = rng.uniform(0, 0.3, (n, n))
    np.fill_diagonal(contra, 0.0)
    return {
        "sample_texts": [[f"answer {i}" for i in range(n)]],
        "semantic_matrix_entail": entail[None],
        "semantic_matrix_contra": contra[None],
    }


def reference_eccentricity(W, thres):
    """Eccentricity as defined in https://arxiv.org/abs/2305.19187."""
    W = (W + W.T) / 2
    D_inverse_sqrt = np.linalg.inv(np.sqrt(np.diag(W.sum(axis=1))))
    L = np.eye(W.shape[0]) - D_inverse_sqrt @ W @ D_inverse_sqrt
    eigenvalues, eigenvectors = eigh(L)
    if thres is not None:
        eigenvectors = eigenvectors[:, eigenvalues < thres]
    # Each row is the embedding of one response
    distances = np.linalg.norm(eigenvectors - eigenvectors.mean(0), 2, axis=1)
    return np.linalg.norm(distances, 2), -distances


@pytest.mark.parametrize("n", [3, 5, 8])
def test_eccentricity_confidences_are_per_response(n):
    stats = make_stats(n)
    U_Ecc, C_Ecc = Eccentricity().U_Eccentricity(0, stats)
    ref_U, ref_C = reference_eccentricity(stats["semantic_matrix_entail"][0], 0.9)

    assert len(C_Ecc) == n
    assert np.allclose(C_Ecc, ref_C)
    assert np.isclose(U_Ecc, ref_U)
    assert np.isclose(U_Ecc, np.linalg.norm(C_Ecc, 2))


def test_eccentricity_without_threshold():
    stats = make_stats()
    U_Ecc, C_Ecc = Eccentricity(thres=None).U_Eccentricity(0, stats)
    ref_U, ref_C = reference_eccentricity(stats["semantic_matrix_entail"][0], None)

    assert np.allclose(C_Ecc, ref_C)
    assert np.isclose(U_Ecc, ref_U)
    assert np.isclose(Eccentricity(thres=None)(stats)[0], ref_U)

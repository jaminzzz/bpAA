"""jacobian calculations."""
import numpy as np
from itertools import combinations
from scipy.stats import rankdata
from bpaa.utils.rna_utils import average_product_correction

def _validate_jacobian(jacobian):
    jacobian = np.asarray(jacobian)
    if jacobian.ndim != 4:
        raise ValueError(f'categorical Jacobian must have four axes (L, 4, L, 4); got {jacobian.shape}')
    if jacobian.shape[1] != 4 or jacobian.shape[3] != 4:
        raise ValueError(f'categorical Jacobian base axes must both have size 4; got {jacobian.shape}')
    if jacobian.shape[0] != jacobian.shape[2]:
        raise ValueError(f'categorical Jacobian source and target lengths must match; got {jacobian.shape}')
    if not np.isfinite(jacobian).all():
        raise ValueError('categorical Jacobian contains NaN or infinity')
    return jacobian

def center_categorical_jacobian(jacobian, *, copy=True):
    """Zero-center a categorical Jacobian along each of its four axes."""
    source = _validate_jacobian(jacobian)
    if not np.issubdtype(source.dtype, np.floating):
        centered = source.astype(np.float64, copy=True)
    elif copy:
        centered = source.copy()
    else:
        centered = source
    for axis in range(4):
        centered -= centered.mean(axis=axis, keepdims=True)
    return centered

def symmetrize_categorical_jacobian(jacobian):
    """Average J[i,a,j,b] with the reverse effect J[j,b,i,a]."""
    jacobian = _validate_jacobian(jacobian)
    return 0.5 * (jacobian + jacobian.transpose(2, 3, 0, 1))

def categorical_jacobian_to_contact(jacobian, *, center=True, symmetrize=True, apc=True, epsilon=1e-12):
    """Reduce a categorical Jacobian to an (L, L) contact score map."""
    work = _validate_jacobian(jacobian)
    if center:
        work = center_categorical_jacobian(work)
    else:
        work = work.copy()
    if symmetrize:
        work = symmetrize_categorical_jacobian(work)
    accumulation_dtype = np.float64 if work.dtype == np.float64 else np.float32
    work = work.astype(accumulation_dtype, copy=False)
    contact = np.sqrt(np.square(work).sum(axis=(1, 3)))
    np.fill_diagonal(contact, 0.0)
    if apc:
        contact = average_product_correction(contact, epsilon=epsilon)
    if symmetrize:
        contact = 0.5 * (contact + contact.T)
    np.fill_diagonal(contact, 0.0)
    return contact

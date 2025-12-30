#!/usr/bin/env python
"""
Prior probability functions for Bayesian photometric redshift inference.

This module implements various prior probability functions used in the FrankenZ
Bayesian framework for photometric redshift estimation. Priors play a crucial
role in Bayesian inference by incorporating external knowledge or assumptions
about the probability distribution of model parameters before observing the data.

The module supports two main types of priors:
1. Uniform priors - assume equal probability for all redshift values
2. K-Nearest Neighbors (KNN) priors - use data-driven approach to estimate priors

Mathematical Background:
In the Bayesian framework, the posterior probability is proportional to:
P(z|data) ∝ P(data|z) * P(z)

where:
- P(z|data) is the posterior probability of redshift z given the data
- P(data|z) is the likelihood (provided by FrankenZ)
- P(z) is the prior probability of redshift z

KNN Priors:
For KNN priors, we estimate P(z) by finding similar galaxies in the training
set and using their redshift distribution to construct a prior for the target
galaxy. This approach is non-parametric and adapts to the local density of
galaxies in color-magnitude space.

Examples
--------
>>> from frankenz4DESI.priors import get_prior
>>> from frankenz4DESI.config import get_config
>>> from argparse import Namespace
>>> 
>>> # Configure for KNN prior
>>> args = Namespace(
...     cfg=None, 
...     opts=['MODEL.PRIOR.TYPE', 'knn', 'MODEL.PRIOR.KTREE', '25'],
...     model=None, data=None, output=None
... )
>>> config = get_config(args)
>>> prior_func = get_prior(config)
>>> 
>>> # The prior function can then be used in the Bayesian inference pipeline
>>> # prior_probs = prior_func(model_data, model_err, model_mask, 
>>> #                         data, data_err, data_mask, transform)

See Also
--------
- FrankenZ paper: Speagle & Eisenstein (2015) for the original algorithm
- Bayesian inference fundamentals
- K-Nearest Neighbors algorithm
"""

import sys
import numpy as np
from scipy.special import logsumexp
from frankenz.pdf import loglike
from tqdm import tqdm
from functools import partial
from yacs.config import CfgNode as CN

from .utils import construct_KDTree




def _prior_knn(model, model_err, model_mask, data, data_err, data_mask, transform,
               K=25, k=20, verbose=True, leafsize=10, compact_nodes=True, copy_data=False, balanced_tree=True, 
               boxsize=None, eps=1e-3, p=2, distance_upper_bound=np.inf):
    """
    Compute K-Nearest Neighbors prior probability for Bayesian inference.
    
    This function implements a data-driven prior using K-Nearest Neighbors approach.
    For each model galaxy, it finds similar galaxies in the training data using
    KDTree spatial indexing and computes a prior based on the redshift distribution
    of these similar galaxies.
    
    The algorithm works by:
    1. Building KDTree indices for the training data
    2. For each model galaxy, finding its K nearest neighbors in K different trees
    3. Computing the log-likelihood for all training galaxies
    4. Using the log-likelihood values of the unique neighbors to form the prior
    
    Parameters
    ----------
    model : np.ndarray
        Model galaxy flux/photometry measurements.
        Shape: (N_model, N_bands) where N_bands is the number of photometric bands.
    model_err : np.ndarray
        Model galaxy flux/photometry errors.
        Shape: (N_model, N_bands) - same shape as model.
    model_mask : np.ndarray
        Boolean mask indicating valid measurements for model galaxies.
        Shape: (N_model, N_bands) - True where measurements are valid.
    data : np.ndarray
        Training data galaxy flux/photometry measurements.
        Shape: (N_data, N_bands).
    data_err : np.ndarray
        Training data galaxy flux/photometry errors.
        Shape: (N_data, N_bands).
    data_mask : np.ndarray
        Boolean mask for valid training data measurements.
        Shape: (N_data, N_bands).
    transform : callable
        Photometric transformation function to apply to flux measurements.
        Takes (flux, err) and returns (transformed_flux, transformed_err).
    K : int, optional
        Number of KDTree ensembles to build. Default: 25.
        Higher values provide more robust neighbor finding but increase computation time.
    k : int, optional
        Number of nearest neighbors to find per ensemble. Default: 20.
        Total unique neighbors will be up to K*k.
    verbose : bool, optional
        Whether to print progress information. Default: True.
    leafsize : int, optional
        Leaf size for KDTree construction. Default: 10.
        Affects memory usage and query speed.
    compact_nodes : bool, optional
        Whether to use compact KDTree nodes. Default: True.
        Reduces memory usage but may increase query time.
    copy_data : bool, optional
        Whether to copy data for KDTree. Default: False.
        Saves memory but makes trees read-only.
    balanced_tree : bool, optional
        Whether to build balanced KDTree. Default: True.
        Improves query performance.
    boxsize : float or None, optional
        Box size constraint for KDTree. Default: None.
        Limits search to specified distance range.
    eps : float, optional
        Relative error for KDTree queries. Default: 1e-3.
    p : float, optional
        Minkowski p-norm for distance calculation. Default: 2 (Euclidean).
    distance_upper_bound : float, optional
        Maximum distance for neighbor search. Default: np.inf.
        
    Returns
    -------
    model_lnprior : np.ndarray
        Log prior probabilities for each model galaxy.
        Shape: (N_model,) containing log(P(z)) values.
        
    Notes
    -----
    - This function uses multiple KDTree ensembles to provide robust neighbor finding
    - The prior is computed in log space for numerical stability
    - Progress is displayed using tqdm if verbose=True
    - Unique neighbors are used to avoid over-counting similar galaxies
    
    Examples
    --------
    >>> # This function is typically called through get_prior()
    >>> from frankenz4DESI.config import get_config
    >>> from argparse import Namespace
    >>> import numpy as np
    >>> 
    >>> # Example usage within the framework
    >>> args = Namespace(cfg=None, opts=['MODEL.PRIOR.TYPE', 'knn'], 
    ...                 model=None, data=None, output=None)
    >>> config = get_config(args)
    >>> prior_func = get_prior(config)
    >>> 
    >>> # The prior function can then be applied
    >>> # lnprior = prior_func(model, model_err, model_mask, 
    >>> #                     data, data_err, data_mask, transform)
    """
    if verbose:
        sys.stderr.write('compute knn prior...\n')
        sys.stderr.flush()
    KDTreeList = construct_KDTree(data, data_err, transform, K, verbose, leafsize=leafsize, 
                                  compact_nodes=compact_nodes, balanced_tree=balanced_tree,
                                  copy_data=copy_data, boxsize=boxsize)
    Nmodel = len(model)
    model_lnprior = np.zeros(Nmodel, dtype=np.float32)
    for idx in tqdm(range(Nmodel), disable=(not verbose), desc='computing knn prior'):
        m, me, mm = list(map(np.atleast_2d, [model[idx], model_err[idx], model_mask[idx]]))
        m_t = np.random.normal(m.repeat(K, axis=0), me.repeat(K, axis=0))
        f_t, _ = transform(m_t, me.repeat(K, axis=0))
        indices = np.array([T.query(f, 
                                    k=k, 
                                    eps=eps, 
                                    p=p, 
                                    distance_upper_bound=distance_upper_bound)[1][0]
                                    for f, T in zip(f_t, KDTreeList)]).flatten()
        idxs = np.unique(indices)
        Nidx = len(idxs)
        ll, _, _ = loglike(m, me, mm, data, data_err, data_mask)
        model_lnprior[idx] = logsumexp(ll[idxs])
    return model_lnprior


def _prior_uniform(model, model_err, model_mask, data, data_err, data_mask, transform):
    """
    Compute uniform prior probability for Bayesian inference.
    
    This function implements a simple uniform prior that assigns equal probability
    to all redshift values. This represents a non-informative prior that does not
    favor any particular redshift range over others.
    
    The uniform prior is appropriate when:
    - No prior knowledge about redshift distribution is available
    - Equal treatment of all redshift values is desired
    - Computational efficiency is prioritized over prior sophistication
    
    Mathematical formulation:
    P(z) = constant for all z in the valid redshift range
    
    Parameters
    ----------
    model : np.ndarray
        Model galaxy flux/photometry measurements.
        Shape: (N_model, N_bands).
    model_err : np.ndarray
        Model galaxy flux/photometry errors.
        Shape: (N_model, N_bands) - same shape as model.
    model_mask : np.ndarray
        Boolean mask indicating valid measurements for model galaxies.
        Shape: (N_model, N_bands).
    data : np.ndarray
        Training data galaxy flux/photometry measurements.
        Shape: (N_data, N_bands).
    data_err : np.ndarray
        Training data galaxy flux/photometry errors.
        Shape: (N_data, N_bands).
    data_mask : np.ndarray
        Boolean mask for valid training data measurements.
        Shape: (N_data, N_bands).
    transform : callable
        Photometric transformation function to apply to flux measurements.
        Takes (flux, err) and returns (transformed_flux, transformed_err).
        
    Returns
    -------
    prior_probs : np.ndarray
        Uniform prior probabilities for each model galaxy.
        Shape: (N_model,) containing equal probability values (all 1.0).
        
    Notes
    -----
    - This function ignores all input parameters except the number of model galaxies
    - Returns log-probabilities (all zeros in log space, equivalent to 1.0 in linear space)
    - Computationally very efficient compared to KNN priors
    - Suitable for initial testing and baseline comparisons
    
    Examples
    --------
    >>> # This function is typically called through get_prior()
    >>> from frankenz4DESI.config import get_config
    >>> from argparse import Namespace
    >>> import numpy as np
    >>> 
    >>> # Configure for uniform prior
    >>> args = Namespace(cfg=None, opts=['MODEL.PRIOR.TYPE', 'uniform'],
    ...                 model=None, data=None, output=None)
    >>> config = get_config(args)
    >>> prior_func = get_prior(config)
    >>> 
    >>> # Apply uniform prior (returns array of 1.0s)
    >>> # lnprior = prior_func(model, model_err, model_mask,
    >>> #                     data, data_err, data_mask, transform)
    >>> # print(lnprior)  # All values will be 0.0 (log(1.0))
    """
    return np.ones(model.shape[0], dtype=float)


def get_prior(config: CN):
    """
    Get prior probability function based on configuration settings.
    
    This factory function returns the appropriate prior probability function
    based on the configuration settings. It supports different prior types
    and automatically configures the prior function with the appropriate
    parameters from the configuration system.
    
    The returned function can be used to compute prior probabilities for
    Bayesian inference in the FrankenZ photometric redshift estimation pipeline.
    
    Parameters
    ----------
    config : yacs.config.CfgNode
        Configuration node containing prior parameters.
        Expected structure:
        - config.MODEL.PRIOR.TYPE: prior type ('uniform' or 'knn')
        - config.MODEL.PRIOR.KTREE: number of KDTree ensembles for KNN prior
        - config.MODEL.PRIOR.KPOINT: number of neighbors per ensemble
        - config.MODEL.PRIOR.LEAFSIZE: KDTree leaf size
        - config.MODEL.PRIOR.COMPACT_NODES: whether to use compact KDTree nodes
        - config.MODEL.PRIOR.COPY_DATA: whether to copy data for KDTree
        - config.MODEL.PRIOR.BALANCED_TREE: whether to build balanced KDTree
        - config.MODEL.PRIOR.BOXSIZE: box size constraint for KDTree
        - config.MODEL.PRIOR.EPS: relative error for KDTree queries
        - config.MODEL.PRIOR.LPNORM: Minkowski p-norm for distance calculation
        - config.MODEL.PRIOR.DISTANCE_UPPER_BOUND: maximum distance for search
        
    Returns
    -------
    prior_func : callable
        A function that computes prior probabilities for Bayesian inference.
        Function signature:
        func(model, model_err, model_mask, data, data_err, data_mask, transform)
        
        Parameters:
        - model: model galaxy flux/photometry measurements
        - model_err: model galaxy flux/photometry errors
        - model_mask: boolean mask for valid model measurements
        - data: training data galaxy flux/photometry measurements
        - data_err: training data galaxy flux/photometry errors
        - data_mask: boolean mask for valid training data measurements
        - transform: photometric transformation function
        
        Returns:
        - prior_probs: prior probabilities for each model galaxy
        
    Raises
    ------
    NotImplementedError
        If the specified prior type is not supported.
        
    Examples
    --------
    >>> from frankenz4DESI.config import get_config
    >>> from argparse import Namespace
    >>> from frankenz4DESI.priors import get_prior
    >>> 
    >>> # Configure for KNN prior
    >>> args = Namespace(
    ...     cfg=None, 
    ...     opts=['MODEL.PRIOR.TYPE', 'knn', 'MODEL.PRIOR.KTREE', '25'],
    ...     model=None, data=None, output=None
    ... )
    >>> config = get_config(args)
    >>> prior_func = get_prior(config)
    >>> 
    >>> # The prior function can then be used in the inference pipeline
    >>> # lnprior = prior_func(model_data, model_err, model_mask,
    ... #                     training_data, training_err, training_mask, transform)
    >>> 
    >>> # Configure for uniform prior
    >>> args_uniform = Namespace(
    ...     cfg=None, opts=['MODEL.PRIOR.TYPE', 'uniform'],
    ...     model=None, data=None, output=None
    ... )
    >>> config_uniform = get_config(args_uniform)
    >>> uniform_prior = get_prior(config_uniform)
    
    Notes
    -----
    - This function uses functools.partial to pre-configure prior functions
    - For KNN priors, all KDTree parameters are passed through from config
    - The returned function maintains consistent signature across prior types
    - KNN priors are more computationally intensive but potentially more accurate
    - Uniform priors are computationally efficient and suitable for testing
    """
    if config.MODEL.PRIOR.TYPE == 'uniform':
        return _prior_uniform
    elif config.MODEL.PRIOR.TYPE == 'knn':
        return partial(_prior_knn, 
                       K=config.MODEL.PRIOR.KTREE, 
                       k=config.MODEL.PRIOR.KPOINT,
                       verbose=config.VERBOSE,
                       leafsize=config.MODEL.PRIOR.LEAFSIZE,
                       compact_nodes=config.MODEL.PRIOR.COMPACT_NODES,
                       copy_data=config.MODEL.PRIOR.COPY_DATA,
                       balanced_tree=config.MODEL.PRIOR.BALANCED_TREE,
                       boxsize=config.MODEL.PRIOR.BOXSIZE,
                       eps=config.MODEL.PRIOR.EPS,
                       p=config.MODEL.PRIOR.LPNORM,
                       distance_upper_bound=config.MODEL.PRIOR.DISTANCE_UPPER_BOUND)
    else:
        raise NotImplementedError(f"Prior type '{config.MODEL.PRIOR.TYPE}' has not been implemented. "
                                 f"Supported types are: 'uniform', 'knn'")
    
    




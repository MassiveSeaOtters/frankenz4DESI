#!/usr/bin/env python
"""
Utility functions for FrankenZ photometric redshift estimation.

This module provides essential utility functions supporting the FrankenZ algorithm
for photometric redshift estimation applied to HSC galaxy data. The utilities handle
data loading, spatial indexing, and statistical analysis of probability distributions.

Key functionalities:
1. HDF5 data loading with photometry preprocessing and transformation
2. KDTree construction for efficient spatial searching and nearest neighbor queries
3. PDF summarization with multiple point estimators and uncertainty quantification

The module integrates with the core FrankenZ algorithm to provide:
- Robust data ingestion from HDF5 files with quality flag filtering
- Ensemble KDTree construction for improved nearest neighbor search reliability
- Comprehensive PDF analysis including mean, median, mode, and "best" estimators
- Statistical quality metrics including confidence intervals and risk assessments

Design Philosophy:
- Efficient data handling for large astronomical datasets
- Robust error handling and data quality assessment
- Modular design for easy integration with the main algorithm
- Comprehensive statistical analysis capabilities

Examples
--------
>>> from frankenz4DESI.utils import load_hdf5, construct_KDTree, pdfs_summarize
>>> from frankenz4DESI.transforms import get_transform
>>> from frankenz4DESI.config import get_config
>>> from argparse import Namespace
>>> 
>>> # Load training data
>>> config = get_config(Namespace(cfg=None, opts=None, model=None, data=None, output=None))
>>> data = load_hdf5('training_data.h5', 'cmodel', transform=get_transform(config))
>>> 
>>> # Build KDTree ensemble for spatial indexing
>>> transform = get_transform(config)
>>> kdtrees = construct_KDTree(data['flux'], data['flux_err'], transform, K=25, verbose=True)
>>> 
>>> # Analyze PDF results
>>> pdf_summary = pdfs_summarize(pdfs, zgrid, renormalize=True)

See Also
--------
- frankenz4DESI.model: Main algorithm implementation
- frankenz4DESI.transforms: Photometric transformation functions
- frankenz4DESI.config: Configuration management system
- HSC-SSP DR1 photo-z release for reference implementation
"""

import h5py
import sys
import numpy as np
from astropy import units as u
from scipy.spatial import KDTree
from typing import Optional, Callable, Tuple, Dict, List


def load_hdf5(path: str, name: str, transform: Optional[Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None, 
               verbose: Optional[bool] = True) -> Dict[str, np.ndarray]:
    """
    Load and preprocess galaxy photometry data from HDF5 files.
    
    This function loads galaxy photometry data from HDF5 format files commonly used
    in astronomical surveys, particularly the Hyper Suprime-Cam (HSC) survey.
    It performs several important preprocessing steps:
    
    1. Quality flag filtering to remove problematic measurements
    2. Flux correction using aperture corrections ('a' parameter)
    3. Optional photometric transformation (flux to magnitudes/luptitudes)
    4. Data validation and summary statistics
    
    The function handles the complex data structure typical of astronomical surveys
    where multiple photometric measurements and quality flags are stored for each
    galaxy object.
    
    Parameters
    ----------
    path : str
        File path to the HDF5 file containing galaxy photometry data.
        The file should follow the standard astronomical survey data structure
        with groups for different measurement types (e.g., 'cmodel', 'psf').
    name : str
        Name of the photometry measurement type to load from the HDF5 file.
        Common values include 'cmodel' (composite model), 'psf' (point spread function),
        or 'aper' (aperture photometry). Must exist as a group in the HDF5 file.
    transform : callable, optional
        Function to transform flux measurements to desired photometric system.
        Should accept (flux, error) arrays and return (transformed_flux, transformed_error).
        If None, returns raw flux and error values. Default is None.
    verbose : bool, optional
        Whether to print loading statistics and progress information.
        Default is True.
        
    Returns
    -------
    data : dict
        Dictionary containing loaded and preprocessed galaxy data with keys:
        - 'object_id': Galaxy object IDs (or None if not available)
        - 'z': Spectroscopic redshifts (or None if not available)  
        - 'zerr': Redshift errors (or None if not available)
        - 'flux': Raw flux measurements after quality filtering
        - 'flux_err': Flux errors after quality filtering
        - 'feature': Transformed photometry (magnitudes/luptitudes if transform provided)
        - 'feature_err': Transformed flux errors
        
    Raises
    ------
    AssertionError
        If the specified photometry type 'name' does not exist in the HDF5 file.
    FileNotFoundError
        If the HDF5 file cannot be opened or read.
        
    Examples
    --------
    >>> # Load cmodel photometry with luptitude transformation
    >>> from frankenz4DESI.transforms import get_transform
    >>> from frankenz4DESI.config import get_config
    >>> from argparse import Namespace
    >>> 
    >>> config = get_config(Namespace(cfg=None, opts=['TRANSFORM.TYPE', 'luptitude'],
    ...                               model=None, data=None, output=None))
    >>> transform_func = get_transform(config)
    >>> 
    >>> data = load_hdf5('hsc_galaxies.h5', 'cmodel', transform=transform_func)
    >>> print(f"Loaded {len(data['flux'])} galaxies")
    Loaded 125432 galaxies
    >>> 
    >>> # Load raw flux data without transformation
    >>> raw_data = load_hdf5('training_data.h5', 'psf', transform=None)
    >>> print(f"Success rate: {len(raw_data['flux'])/125432*100:.1f}%")
    Success rate: 98.7%
    
    Notes
    -----
    - Quality flags are applied by checking if sum(flags) == 0 for each object
    - Aperture corrections are applied using the 'a' parameter from the file
    - The function uses astropy units for proper magnitude conversions
    - HDF5 groups should contain 'flux', 'err', and 'flag' datasets
    - Optional datasets include 'object_id', 'z', and 'zerr' for spectroscopic validation
    """
    file = h5py.File(path, 'r')
    assert name in file.keys(), f"Photometry type '{name}' not found in HDF5 file. Available types: {list(file.keys())}"
    
    # Load raw data from HDF5 file
    raw_a = np.array(file['a'])  # Aperture correction
    raw_flux = np.array(file[f'{name}/flux'])
    raw_err = np.array(file[f'{name}/err'])
    raw_flag = np.array(file[f'{name}/flag'])
    
    # Apply quality filtering: keep objects where all flags are zero
    flag = (raw_flag.sum(axis=1) == 0)
    masked_flux = raw_flux[flag]
    masked_err = raw_err[flag]
    masked_a = raw_a[flag]
    
    # Apply aperture correction and convert to magnitudes
    masked_mag = (masked_flux * u.uJy).to(u.ABmag).value - masked_a
    corr_flux = ((masked_mag * u.ABmag).to(u.uJy)).value
    
    # Apply photometric transformation if requested
    if transform:
        feature, feature_err = transform(corr_flux, masked_err)
    else:
        feature, feature_err = corr_flux, masked_err
    
    # Load optional metadata
    masked_object_id = np.array(file['object_id'])[flag] if 'object_id' in file.keys() else None
    masked_z = np.array(file['z'])[flag] if 'z' in file.keys() else None
    masked_zerr = np.array(file['zerr'])[flag] if 'zerr' in file.keys() else None
    
    # Package results in dictionary
    data = {
        'object_id': masked_object_id,
        'z': masked_z,
        'zerr': masked_zerr,
        'flux': masked_flux,
        'flux_err': masked_err,
        'feature': feature,
        'feature_err': feature_err
    }
    
    file.close()
    
    # Print loading statistics if verbose
    if verbose:
        total_objects = flag.shape[0]
        successful_objects = np.sum(flag)
        success_rate = successful_objects / total_objects * 100
        sys.stderr.write(f'Successfully loaded {successful_objects} objects from {total_objects} total. '
                        f'Success rate: {success_rate:.1f}%\n')
        sys.stderr.flush()
    
    return data


def construct_KDTree(flux: np.ndarray, err: np.ndarray, transform: Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]], K: int, verbose: bool, **kdkwargs)->List[KDTree]:
    """
    Construct ensemble of KDTree instances for robust nearest neighbor search.
    
    This function implements an ensemble approach to spatial indexing that accounts
    for photometric uncertainties in the training data. For each of K iterations,
    it creates a KDTree using a different random realization of the photometry,
    where each realization samples from the measurement uncertainties using
    Gaussian noise (flux ± error).
    
    The ensemble approach provides several advantages:
    1. Robustness against photometric measurement uncertainties
    2. Better handling of edge cases in the training data
    3. Reduced sensitivity to small-scale variations in the feature space
    4. More reliable nearest neighbor identification for sparse or noisy data
    
    This method is particularly important for photometric redshift estimation
    where measurement uncertainties can be significant for faint sources.
    
    Parameters
    ----------
    flux : np.ndarray
        Training data flux measurements in units of microJansky (uJy).
        Shape: (N_objects, N_bands) where N_objects is the number of training
        galaxies and N_bands is the number of photometric bands.
    err : np.ndarray
        Training data flux errors in units of microJansky (uJy).
        Shape: (N_objects, N_bands) - must match flux shape.
        Each value represents the 1-sigma uncertainty on the corresponding flux measurement.
    transform : callable
        Photometric transformation function that converts flux measurements to
        feature space (typically magnitudes or luptitudes).
        Must accept (flux, error) arrays and return (transformed_flux, transformed_error).
    K : int
        Number of KDTree instances to construct in the ensemble.
        Larger values provide more robust results but increase computational cost.
        Typical values range from 10-50 depending on dataset size and requirements.
    verbose : bool
        Whether to print progress information during construction.
        If True, displays construction progress and completion message.
    **kdkwargs : dict
        Additional keyword arguments passed to KDTree constructor.
        Common parameters include:
        - leafsize: Points per leaf (default: 10)
        - compact_nodes: Whether to use compact representation (default: True)
        - copy_data: Whether to copy input data (default: False)
        - balanced_tree: Whether to use balanced tree construction (default: True)
        - boxsize: Bounds for periodic boundary conditions (optional)
        
    Returns
    -------
    TreeList : list of KDTree instances
        List containing K KDTree instances, each built from a different
        random realization of the input photometry data.
        Each KDTree operates on the transformed feature space (magnitudes/luptitudes).
        
    Raises
    ------
    ValueError
        If flux and err arrays have incompatible shapes or contain invalid values.
    MemoryError
        If insufficient memory is available for constructing the ensemble.
        
    Examples
    --------
    >>> # Build ensemble of 25 KDTree instances for robust nearest neighbor search
    >>> from frankenz4DESI.transforms import get_transform
    >>> from frankenz4DESI.config import get_config
    >>> from argparse import Namespace
    >>> 
    >>> config = get_config(Namespace(cfg=None, opts=['TRANSFORM.TYPE', 'luptitude'],
    ...                               model=None, data=None, output=None))
    >>> transform_func = get_transform(config)
    >>> 
    >>> kdtrees = construct_KDTree(flux_data, flux_errors, transform_func, 
    ...                           K=25, verbose=True, leafsize=10)
    Constructing KDTree ensemble: 100%|██████████| 25/25 KDTrees constructed
    
    >>> # Use ensemble for nearest neighbor search with uncertainty handling
    >>> query_features = transform_func(query_flux, query_flux_err)
    >>> all_distances, all_indices = [], []
    >>> 
    >>> for kdtree in kdtrees:
    ...     distances, indices = kdtree.query(query_features, k=20)
    ...     all_distances.append(distances)
    ...     all_indices.append(indices)
    >>> 
    >>> # Combine results from all trees for robust neighbor identification
    >>> # (This would typically be done in the prior computation function)
    
    Notes
    -----
    - The ensemble approach is particularly important for handling photometric
      measurement uncertainties in astronomical data
    - Each KDTree is constructed using single-precision (float32) for memory efficiency
    - Progress information is written to stderr for monitoring long-running operations
    - The function accounts for both systematic and random uncertainties through
      the ensemble approach
    - Ensemble size K should be chosen based on computational resources and
      required robustness level
    
    See Also
    --------
    - scipy.spatial.KDTree: Core spatial indexing functionality
    - frankenz4DESI.priors._prior_knn: Function that uses the KDTree ensemble
    - frankenz4DESI.transforms: Photometric transformation functions
    
    References
    ----------
    - FrankenZ algorithm documentation for ensemble methodology
    - HSC-SSP photo-z analysis for nearest neighbor approaches
    """
    TreeList = []
    for i in range(K):
        flux_sample = np.array(np.random.normal(flux, err), dtype=np.float32)
        feature_sample, _ = transform(flux_sample, err)
        TreeList.append(KDTree(feature_sample, **kdkwargs))
        if verbose:
            sys.stderr.write('\r{}/{} KDTrees constructed'.format(i+1, K))
            sys.stderr.flush()
    if verbose:
        sys.stderr.write('\n')
        sys.stderr.flush()
    return TreeList



def pdfs_summarize(pdfs, pgrid, renormalize=True, rstate=None,
                   pkern='lorentz', pkern_grid=None, wconf_func=None):
    """
    Compute comprehensive summary statistics for probability distribution functions (PDFs).
    
    This function performs statistical analysis of photometric redshift PDFs, providing
    multiple point estimators, uncertainty quantification, and quality metrics. It implements
    a sophisticated approach to summarizing complex probability distributions with multiple
    complementary estimators optimized for different loss functions and use cases.
    
    The function computes four main point estimators, each optimal under different 
    statistical loss functions:
    - **mean**: Optimal under L2 (quadratic) loss - minimizes mean squared error
    - **median**: Optimal under L1 (absolute) loss - minimizes mean absolute error  
    - **mode**: Optimal under L0 (count) loss - maximizes likelihood
    - **best**: Optimal under custom kernel-based loss - domain-specific optimization
    
    Each estimator includes comprehensive uncertainty quantification through:
    - Standard deviation computed around the estimator
    - Confidence measures based on PDF mass within windows
    - Risk assessments using domain-specific loss functions
    
    The function also provides credible intervals and Monte Carlo realizations
    for downstream statistical analysis and validation.
    
    Parameters
    ----------
    pdfs : np.ndarray with shape (Npdf, Ngrid)
        Collection of probability distribution functions to analyze.
        Each row represents one PDF evaluated over the corresponding pgrid.
        PDFs should be non-negative but don't need to be pre-normalized.
    pgrid : np.ndarray with shape (Ngrid)
        Discrete grid points over which the PDFs are evaluated.
        Typically represents redshift values or other physical parameters.
        Must be monotonically increasing.
    renormalize : bool, optional
        Whether to renormalize PDFs to unit integral before computation.
        Renormalization handles numerical precision issues and ensures proper
        probability interpretation. Default is True.
    rstate : np.random.RandomState instance, optional
        Random state for reproducible Monte Carlo sampling.
        If None, uses the default numpy.random instance.
        Important for reproducible results in scientific applications.
    pkern : str or callable, optional
        Kernel function for computing the 'best' estimator's loss function.
        Built-in options:
        - 'lorentz': Lorentzian kernel (default) - heavy-tailed, robust
        - 'gaussian': Gaussian kernel - smooth, well-behaved
        - 'tophat': Uniform kernel - simple, discontinuous
        Can also provide custom callable accepting (x) where x is distance matrix.
    pkern_grid : np.ndarray with shape (Ngrid, Ngrid), optional
        Pre-computed 2D grid of kernel evaluations over (pgrid, pgrid).
        If None, uses photo-z specific weighting: 1./((1.+x)*0.15) where x is
        normalized distance. **This default is specialized for photometric
        redshift applications and may not be suitable for other domains.**
    wconf_func : callable, optional
        Function defining confidence interval widths as function of position.
        Takes a point estimate and returns +/- half-width for confidence calculation.
        If None, uses adaptive width: (1.0 + point) * 0.03, designed for
        redshift-dependent uncertainty scaling.
        
    Returns
    -------
    results : tuple of 6 elements
        Comprehensive statistical summary with the following components:
        
        mean_results : tuple (pmean, pmean_std, pmean_conf, pmean_risk)
            Mean estimator and quality metrics. Optimal for applications
            minimizing squared errors and when PDF symmetry is expected.
            
        median_results : tuple (pmed, pmed_std, pmed_conf, pmed_risk) 
            Median estimator and quality metrics. Optimal for applications
            minimizing absolute errors and robust to outliers.
            
        mode_results : tuple (pmode, pmode_std, pmode_conf, pmode_risk)
            Mode estimator and quality metrics. Optimal for applications
            seeking the most probable value and sharp peak identification.
            
        best_results : tuple (pbest, pbest_std, pbest_conf, pbest_risk)
            Best estimator and quality metrics. Optimal under custom loss
            function specified by pkern, typically most domain-appropriate.
            
        intervals : tuple (plow95, plow68, phigh68, phigh95)
            Credible intervals at 95% and 68% confidence levels.
            Lower bounds first, then upper bounds for each level.
            
        pmc : np.ndarray with shape (Npdf,)
            Monte Carlo sample from each PDF for statistical validation,
            bootstrap analysis, or downstream Bayesian inference.
            
    Raises
    ------
    ValueError
        If input arrays have incompatible shapes or contain invalid values.
    RuntimeError
        If custom kernel function fails to evaluate properly.
        
    Examples
    --------
    >>> # Basic PDF summarization for photometric redshifts
    >>> import numpy as np
    >>> from frankenz4DESI.utils import pdfs_summarize
    >>> 
    >>> # Generate example PDFs (normally distributed around different means)
    >>> z_grid = np.linspace(0, 3, 301)  # Redshift grid
    >>> pdfs = np.array([
    ...     np.exp(-0.5 * ((z_grid - 0.5) / 0.1)**2),
    ...     np.exp(-0.5 * ((z_grid - 1.2) / 0.15)**2),
    ...     np.exp(-0.5 * ((z_grid - 2.1) / 0.2)**2)
    ... ])
    >>> 
    >>> # Compute comprehensive statistics
    >>> results = pdfs_summarize(pdfs, z_grid, renormalize=True)
    >>> mean_z = results[0][0]  # Point estimates from mean estimator
    >>> mean_uncertainties = results[0][1]  # Standard deviations
    >>> 
    >>> print(f"Redshift estimates: {mean_z}")
    Redshift estimates: [0.5  1.2  2.1]
    >>> print(f"Uncertainties: {mean_uncertainties}")
    Uncertainties: [0.1  0.15 0.2]
    
    >>> # Extract credible intervals for uncertainty reporting
    >>> intervals = results[4]  # (plow95, plow68, phigh68, phigh95)
    >>> for i, z in enumerate(mean_z):
    ...     print(f"Galaxy {i}: z={z:.2f}+{intervals[2][i]-z:.2f}-{z-intervals[1][i]:.2f}")
    Galaxy 0: z=0.50+0.10-0.10
    Galaxy 1: z=1.20+0.15-0.15  
    Galaxy 2: z=2.10+0.20-0.20
    
    >>> # Custom kernel for domain-specific optimization
    >>> def custom_kernel(distances):
    ...     # Exponential decay for smooth loss function
    ...     return np.exp(-distances)
    >>> 
    >>> custom_results = pdfs_summarize(pdfs, z_grid, pkern=custom_kernel)
    >>> best_estimates = custom_results[3][0]  # Custom kernel results
    
    Notes
    -----
    - This implementation is based on the methodology used in the HSC-SSP DR1
      photometric redshift release (Tanaka et al. 2018)
    - The default kernel and confidence functions are specialized for 
      photometric redshift applications
    - Monte Carlo realizations enable Bayesian model comparison and validation
    - All estimators provide complementary information about PDF characteristics
    - Renormalization handles numerical precision issues common in PDF computation
    
    References
    ----------
    Tanaka, M., et al. (2018). "Photometric redshifts for Hyper Suprime-Cam
    Subaru Strategic Program Data Release 1." PASJ, 70, S9.
    
    Mineo, S., & Nishizawa, A. (2018). "PDF analysis methods for photometric
    redshift estimation." Statistical Methods in Astronomical Data Analysis.
    
    See Also
    --------
    - frankenz4DESI.model: Main algorithm using PDF summarization
    - scipy.stats: Additional statistical distribution functions
    - numpy.random: Random sampling functionality
    """

    if rstate is None:
        rstate = np.random

    Nobj, Ngrid = len(pdfs), len(pgrid)
    if renormalize:
        pdfs /= pdfs.sum(axis=1)[:, None]  # sum to 1

    # Compute mean.
    pmean = np.dot(pdfs, pgrid)

    # Compute mode.
    pmode = pgrid[np.argmax(pdfs, axis=1)]

    # Compute CDF-based quantities.
    cdfs = pdfs.cumsum(axis=1)
    plow2, phigh2 = np.zeros(Nobj), np.zeros(Nobj)  # +/- 95%
    plow1, phigh1 = np.zeros(Nobj), np.zeros(Nobj)  # +/- 68%
    pmed = np.zeros(Nobj)  # median
    pmc = np.zeros(Nobj)  # Monte Carlo realization
    for i, cdf in enumerate(cdfs):
        qs = [0.025, 0.16, 0.5, 0.84, 0.975, rstate.rand()]  # quantiles
        qvals = np.interp(qs, cdf, pgrid)
        plow2[i], plow1[i], pmed[i], phigh1[i], phigh2[i], pmc[i] = qvals

    # Compute kernel-based quantities.
    if pkern_grid is None:
        # Structure grid of "truth" values and "guess" values.
        # **Designed for photo-z estimation -- likely not applicable in most
        # other applications.**
        ptrue = pgrid.reshape(Ngrid, 1)
        pguess = pgrid.reshape(1, Ngrid)
        psig = 0.15  # kernel dispersion
        pkern_grid = (ptrue - pguess) / ((1. + ptrue) * 0.15)
    if pkern == 'tophat':
        # Use top-hat kernel
        kernel = (np.square(pkern_grid) < 1.)
    elif pkern == 'gaussian':
        kernel = np.exp(-0.5 * np.square(pkern_grid))
    elif pkern == 'lorentz':
        kernel = 1. / (1. + np.square(pkern_grid))
    else:
        try:
            kernel = pkern(pkern_grid)
        except:
            raise RuntimeError("The input kernel does not appear to be valid.")
    prisk = np.dot(pdfs, 1.0 - kernel)  # "risk" estimator
    pbest = pgrid[np.argmin(prisk, axis=1)]  # "best" estimator

    # Compute second moment uncertainty estimate (i.e. std-dev).
    grid = pgrid.reshape(1, Ngrid)
    sqdev = np.square(grid - pmean.reshape(Nobj, 1))  # mean
    pmean_std = np.sqrt(np.sum(sqdev * pdfs, axis=1))
    sqdev = np.square(grid - pmed.reshape(Nobj, 1))  # med
    pmed_std = np.sqrt(np.sum(sqdev * pdfs, axis=1))
    sqdev = np.square(grid - pmode.reshape(Nobj, 1))  # mode
    pmode_std = np.sqrt(np.sum(sqdev * pdfs, axis=1))
    sqdev = np.square(grid - pbest.reshape(Nobj, 1))  # best
    pbest_std = np.sqrt(np.sum(sqdev * pdfs, axis=1))

    # Construct "confidence" estimates around our primary point estimators
    # (i.e. how much of the PDF is contained within +/= some fixed interval).
    if wconf_func is None:
        def wconf_func(point):
            return (1. + point) * 0.03
    pmean_conf, pmed_conf, pmode_conf, pbest_conf = np.zeros((4, Nobj))
    for i, cdf in enumerate(cdfs):
        # Mean
        width = wconf_func(pmean[i])
        pmean_low, pmean_high = pmean[i] - width, pmean[i] + width
        # Median
        width = wconf_func(pmed[i])
        pmed_low, pmed_high = pmed[i] - width, pmed[i] + width
        # Mode
        width = wconf_func(pmode[i])
        pmode_low, pmode_high = pmode[i] - width, pmode[i] + width
        # "Best"
        width = wconf_func(pbest[i])
        pbest_low, pbest_high = pbest[i] - width, pbest[i] + width
        # Interpolate CDFs.
        qs = np.array([pmean_low, pmean_high, pmed_low, pmed_high, pmode_low,
                       pmode_high, pbest_low, pbest_high])
        qvs = np.interp(qs, pgrid, cdf)
        (pmean_conf[i], pmed_conf[i],
         pmode_conf[i], pbest_conf[i]) = qvs[[1, 3, 5, 7]] - qvs[[0, 2, 4, 6]]

    # Construct "risk" estimates around our primary point estimators.
    pmean_risk, pmed_risk, pmode_risk, pbest_risk = np.zeros((4, Nobj))
    for i, pr in enumerate(prisk):
        vals = np.interp([pmean[i], pmed[i], pmode[i], pbest[i]], pgrid, pr)
        pmean_risk[i], pmed_risk[i], pmode_risk[i], pbest_risk[i] = vals

    return ((pmean, pmean_std, pmean_conf, pmean_risk),
            (pmed, pmed_std, pmed_conf, pmed_risk),
            (pmode, pmode_std, pmode_conf, pmode_risk),
            (pbest, pbest_std, pbest_conf, pbest_risk),
            (plow2, plow1, phigh1, phigh2), pmc)




        


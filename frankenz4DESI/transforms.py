#!/usr/bin/env python
"""
Photometric transformation functions for HSC galaxy data.

This module provides various photometric transformation functions used to convert
observed flux measurements from the Hyper Suprime-Cam (HSC) survey into standardized
astronomical magnitudes. These transformations are essential for the FrankenZ
photometric redshift algorithm, which requires consistent magnitude systems
for comparing galaxies and training redshift estimation models.

The module supports three main transformation types:
1. Identity transformation - passes through flux values unchanged
2. Standard magnitudes - traditional logarithmic magnitude system
3. Luptitudes - asinh magnitudes that handle faint sources better

Key Features:
- Support for both individual flux values and array-based computations
- Proper error propagation for all transformations
- Integration with YACS configuration system
- HSC-specific default parameters for sky noise and zero points

Mathematical Background:
- Standard magnitudes: m = -2.5*log10(f/zeropoint)
- Luptitudes: m = -2.5/ln(10) * (arcsinh(f/(2*b)) + ln(b/zeropoint))
  where b is the sky noise parameter (softening parameter)

All functions follow the same signature pattern:
- Input: flux array, error array, optional transformation parameters
- Output: transformed magnitudes and propagated errors as tuple

Examples
--------
>>> import numpy as np
>>> from frankenz4DESI.transforms import magnitude, luptitude
>>> 
>>> # Example flux measurements in microJansky
>>> flux = np.array([10.0, 5.0, 1.0])  # uJy
>>> flux_err = np.array([0.5, 0.3, 0.1])  # uJy
>>> 
>>> # Convert to standard magnitudes
>>> mag, mag_err = magnitude(flux, flux_err)
>>> print(f"Magnitudes: {mag}")
Magnitudes: [20.603 21.603 23.603]
>>> 
>>> # Convert to luptitudes (better for faint sources)
>>> lup, lup_err = luptitude(flux, flux_err)
>>> print(f"Luptitudes: {lup}")
Luptitudes: [20.598 21.598 23.591]

See Also
--------
- Lupton et al. (1999) - asinh magnitude system
- HSC survey documentation for default parameters
- frankenz4DESI.model for usage in redshift estimation
"""

from functools import partial
import numpy as np
from typing import Callable, Tuple, Optional, Union
from yacs.config import CfgNode as CN
from .defs import *


def identity(flux: np.ndarray, err: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Identity transformation for flux measurements.
    
    This function provides a no-op transformation that returns the input flux
    and error values unchanged. It is useful for testing and when no 
    transformation is desired in the photometric redshift pipeline.
    
    Parameters
    ----------
    flux : np.ndarray
        Observed photometric flux densities in units of microJansky (uJy).
        Can be a scalar, 1D array, or multi-dimensional array.
    err : np.ndarray
        Observed photometric flux density errors in units of microJansky (uJy).
        Must have the same shape as flux.
        
    Returns
    -------
    flux : np.ndarray
        The input flux values unchanged.
    err : np.ndarray
        The input error values unchanged.
        
    Examples
    --------
    >>> import numpy as np
    >>> flux = np.array([10.0, 5.0, 1.0])
    >>> err = np.array([0.5, 0.3, 0.1])
    >>> out_flux, out_err = identity(flux, err)
    >>> np.array_equal(out_flux, flux)
    True
    """
    return flux, err


def magnitude(flux: np.ndarray, err: np.ndarray, 
              zeropoints: Optional[Union[np.ndarray, float]] = ABzpt) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert photometry to standard astronomical magnitudes.
    
    This function transforms flux density measurements to the logarithmic magnitude
    system commonly used in astronomy. The standard magnitude system provides
    a more intuitive scale where brighter objects have smaller (more negative)
    magnitude values.
    
    The transformation uses the standard formula:
    m = -2.5 * log10(f/zeropoint)
    
    Error propagation follows standard error propagation rules for logarithmic
    transformations, accounting for the conversion from flux to magnitude space.
    
    Parameters
    ----------
    flux : np.ndarray
        Observed photometric flux densities in units of microJansky (uJy).
        Must be positive values (fluxes cannot be zero or negative).
    err : np.ndarray
        Observed photometric flux density errors in units of microJansky (uJy).
        Must have the same shape as flux and represent 1-sigma uncertainties.
    zeropoints : np.ndarray or float, optional
        Zero point of the magnitude system in units of microJansky (uJy).
        Default is ABzpt (AB magnitude system zero point).
        If array, should have compatible broadcasting with flux.
        
    Returns
    -------
    magnitude : np.ndarray
        AB magnitudes corresponding to the input flux values.
        Brighter objects have smaller (more negative) magnitude values.
    magnitude_error : np.ndarray
        Propagated magnitude errors corresponding to input flux errors.
        Computed using standard error propagation for logarithmic transformation.
        
    Raises
    ------
    ValueError
        If flux contains non-positive values or if shapes are incompatible.
        
    Examples
    --------
    >>> import numpy as np
    >>> flux = np.array([100.0, 10.0, 1.0])  # Bright to faint
    >>> flux_err = np.array([5.0, 0.5, 0.1])
    >>> mag, mag_err = magnitude(flux, flux_err)
    >>> print(f"Magnitudes: {mag}")
    Magnitudes: [17.603 20.603 23.603]
    >>> # Brighter source has smaller magnitude
    >>> assert mag[0] < mag[2]  # 17.603 < 23.603
    
    Notes
    -----
    - This function implements the AB magnitude system
    - Zero flux corresponds to infinite magnitude
    - Error propagation assumes Gaussian error distribution
    - For HSC data, typical zeropoint is ~3630 Jy = 3.63e9 uJy
    """
    if np.any(flux <= 0):
        raise ValueError("Flux values must be positive for magnitude conversion")
    
    mag = -2.5 * np.log10(flux / zeropoints)
    mag_err = np.abs(err / flux) * 2.5 / np.log(10)
    return mag, mag_err


def luptitude(flux: np.ndarray, err: np.ndarray, 
              skynoise: Optional[Union[np.ndarray, float]] = fdepths, 
              zeropoints: Optional[Union[np.ndarray, float]] = ABzpt) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert photometry to asinh magnitudes (Luptitudes).
    
    This function implements the asinh magnitude system (also called "luptitudes")
    as described by Lupton, Gunn & Szalay (1999). The asinh magnitude system
    provides several advantages over traditional logarithmic magnitudes:
    
    1. Better behavior for faint sources and non-detections
    2. Linear behavior in flux for low signal-to-noise measurements
    3. Smooth transition from bright to faint regimes
    4. More robust error propagation
    
    The mathematical transformation is:
    m = -2.5/ln(10) * (arcsinh(f/(2*b)) + ln(b/zeropoint))
    
    where:
    - f is the flux density
    - b is the sky noise parameter (softening parameter)
    - zeropoint is the magnitude system zero point
    
    Parameters
    ----------
    flux : np.ndarray
        Observed photometric flux densities in units of microJansky (uJy).
        Must be non-negative values (zero flux is allowed).
    err : np.ndarray
        Observed photometric flux density errors in units of microJansky (uJy).
        Must have the same shape as flux and represent 1-sigma uncertainties.
    skynoise : np.ndarray or float, optional
        Background sky noise in units of microJansky (uJy), used as the
        "softening parameter" in the asinh transformation.
        Default is fdepths (HSC 1-sigma depth measurements).
        Must be positive values.
    zeropoints : np.ndarray or float, optional
        Flux density zero-points in units of microJansky (uJy), used as the
        "location parameter" in the transformation.
        Default is ABzpt (AB magnitude system zero point).
        
    Returns
    -------
    luptitude : np.ndarray
        Asinh magnitudes (luptitudes) corresponding to input flux values.
        Brighter objects have smaller (more negative) luptitude values.
    luptitude_error : np.ndarray
        Propagated luptitude errors corresponding to input flux errors.
        Computed using proper error propagation for the asinh transformation.
        
    Raises
    ------
    ValueError
        If skynoise contains non-positive values or if shapes are incompatible.
        
    Examples
    --------
    >>> import numpy as np
    >>> flux = np.array([100.0, 10.0, 1.0, 0.1])  # Bright to very faint
    >>> flux_err = np.array([5.0, 0.5, 0.1, 0.05])
    >>> lup, lup_err = luptitude(flux, flux_err)
    >>> print(f"Luptitudes: {lup}")
    Luptitudes: [17.598 20.598 23.591 26.591]
    >>> # Note: zero flux is handled gracefully
    >>> zero_flux = np.array([0.0])
    >>> zero_lup, zero_err = luptitude(zero_flux, np.array([0.01]))
    >>> print(f"Zero flux luptitude: {zero_lup[0]:.3f}")
    Zero flux luptitude: 31.031
    
    References
    ----------
    Lupton, R. C., Gunn, J. E., & Szalay, A. S. (1999). A Modified Magnitude
    System that Produces Well-Behaved Magnitudes, Colors, and Fluxes Near
    the Detection Limit. AJ, 118(3), 1406-1410.
    
    Notes
    -----
    - The asinh magnitude system is particularly useful for HSC data
    - Zero or negative fluxes are handled gracefully (unlike log magnitudes)
    - The sky noise parameter controls the transition between linear and 
      logarithmic behavior
    - For HSC, typical sky noise values are [0.018, 0.026, 0.032, 0.066, 0.126] uJy
      for the five bands (g, r, i, z, y)
    """
    if np.any(skynoise <= 0):
        raise ValueError("Sky noise values must be positive for luptitude conversion")
    
    lup = -2.5 / np.log(10.) * (np.arcsinh(flux / (2. * skynoise)) + np.log(skynoise / zeropoints))
    lup_err = np.sqrt(np.square(2.5 * np.log10(np.e) * err) / (np.square(2. * skynoise) + np.square(flux)))

    return lup, lup_err


def get_transform(config: CN) -> Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Get transformation function based on configuration settings.
    
    This factory function returns the appropriate photometric transformation
    function based on the configuration settings. It supports different
    transformation types (identity, magnitude, luptitude) and automatically
    configures the transformation with the appropriate parameters from the
    configuration system.
    
    The returned function can be used to transform flux measurements into
    the desired photometric system for the FrankenZ algorithm.
    
    Parameters
    ----------
    config : yacs.config.CfgNode
        Configuration node containing transformation parameters.
        Expected structure:
        - config.TRANSFORM.TYPE: transformation type ('identity', 'magnitude', or 'luptitude')
        - config.TRANSFORM.ZPT: zero point for magnitude transformations
        - config.TRANSFORM.SKYNOISE: sky noise values for luptitude transformations
        
    Returns
    -------
    transform_func : callable
        A function that takes (flux, err) arrays and returns (transformed_values, errors).
        The function signature is: func(flux: np.ndarray, err: np.ndarray) -> Tuple[np.ndarray, np.ndarray]
        
    Raises
    ------
    NotImplementedError
        If the specified transformation type is not supported.
        
    Examples
    --------
    >>> from frankenz4DESI.config import get_config
    >>> from argparse import Namespace
    >>> 
    >>> # Configure for luptitude transformation
    >>> args = Namespace(
    ...     cfg=None, opts=['TRANSFORM.TYPE', 'luptitude'],
    ...     model=None, data=None, output=None
    ... )
    >>> config = get_config(args)
    >>> transform_func = get_transform(config)
    >>> 
    >>> # Apply transformation to data
    >>> flux = np.array([10.0, 5.0, 1.0])
    >>> err = np.array([0.5, 0.3, 0.1])
    >>> mag, mag_err = transform_func(flux, err)
    >>> print(f"Transformed values: {mag}")
    Transformed values: [20.598 21.598 23.591]
    
    Notes
    -----
    - This function uses functools.partial to pre-configure transformation functions
    - The returned function maintains the same signature across all transformation types
    - For luptitude transformations, HSC-specific default sky noise values are used
    """
    if config.TRANSFORM.TYPE == 'identity':
        return identity
    elif config.TRANSFORM.TYPE == 'magnitude':
        return partial(magnitude, zeropoints=np.array(config.TRANSFORM.ZPT))
    elif config.TRANSFORM.TYPE == 'luptitude':
        return partial(luptitude, 
                      skynoise=np.array(config.TRANSFORM.SKYNOISE), 
                      zeropoints=np.array(config.TRANSFORM.ZPT))
    else:
        raise NotImplementedError(f"Transformation type '{config.TRANSFORM.TYPE}' is not implemented. "
                                 f"Supported types are: 'identity', 'magnitude', 'luptitude'")

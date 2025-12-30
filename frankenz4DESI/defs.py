#!/usr/bin/env python
"""
Physical constants and survey parameters for FrankenZ photometric redshift estimation.

This module defines essential astronomical constants and Hyper Suprime-Cam (HSC)
survey parameters used throughout the FrankenZ4DESI implementation. These values
are fundamental for photometric transformations and represent standardized
physical constants and survey-specific measurements.

Key Components:
1. AB magnitude system zeropoint for flux calibration
2. HSC survey 1-sigma depth measurements for each photometric band
3. Unit conversions and calibration constants

The constants in this module are used by:
- frankenz4DESI.transforms: Photometric transformation functions
- frankenz4DESI.priors: Prior probability computations
- frankenz4DESI.utils: Data loading and preprocessing

All flux measurements in the codebase are expected to be in microJansky (uJy)
unless otherwise specified, and all magnitude systems follow the AB standard.

References
----------
- Oke, J. B. (1983). "Secondary standard stars for absolute spectrophotometry."
  AJ, 88, 413-423. (AB magnitude system definition)
- HSC-SSP Data Release 1 paper for survey characteristics and depth measurements
- Fukugita, M., et al. (1996). "The Sloan Digital Sky Survey Photometric System."
  AJ, 111, 1748. (AB magnitude system applications)

See Also
--------
- frankenz4DESI.transforms: Photometric transformation functions
- frankenz4DESI.config: Configuration system
- HSC-SSP documentation for survey specifications
"""

import numpy as np


# AB magnitude zeropoint in microJansky (uJy)
# 
# This constant represents the flux density corresponding to 0th magnitude
# in the AB magnitude system. The AB system is defined such that a source
# with constant flux density f_ν = 3631 Jy has magnitude 0 in all bands.
# 
# ABzpt = 3631 Jy = 3.631 × 10^-6 Jy = 3.631 uJy
# 
# The calculation 10^(-0.4*(-23.9)) converts the AB zeropoint magnitude
# (-23.9) to flux density using the magnitude-flux relationship:
# m_AB = -2.5 * log10(f_ν / 3631 Jy)
# 
# For m_AB = 0: f_ν = 3631 Jy = 3.631 uJy
# 
# This zeropoint is fundamental for converting between AB magnitudes
# and flux densities in photometric transformations.
ABzpt = 10**(-0.4*(-23.9))

# HSC 1-sigma flux depths in microJansky (uJy)
#
# Array containing the 1-sigma depth measurements for each of the five
# HSC photometric bands: g, r, i, z, y.
#
# These values represent the 5-sigma point-source detection limits
# measured by the Hyper Suprime-Cam Subaru Strategic Program (HSC-SSP).
# They are used as "softening parameters" in the asinh magnitude (luptitude)
# transformation and for understanding the survey's sensitivity limits.
#
# Band ordering:
#   Index 0: g-band (green, ~477 nm) - 0.018 uJy
#   Index 1: r-band (red, ~623 nm) - 0.026 uJy  
#   Index 2: i-band (near-infrared, ~775 nm) - 0.032 uJy
#   Index 3: z-band (near-infrared, ~925 nm) - 0.066 uJy
#   Index 4: y-band (near-infrared, ~985 nm) - 0.126 uJy
#
# These depths correspond to 5-sigma limiting magnitudes of approximately:
#   g: ~26.2 mag, r: ~26.6 mag, i: ~26.4 mag, z: ~25.3 mag, y: ~24.5 mag
# (depending on seeing conditions and survey area)
#
# In the context of FrankenZ, these values are used as default sky noise
# parameters in the luptitude transformation and for quality flagging
# based on signal-to-noise considerations.
fdepths = np.array([0.01824022, 0.02636513, 0.03169786, 0.06622622, 0.12619147])
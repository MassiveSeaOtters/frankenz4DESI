#!/usr/bin/env python
"""
Configuration management system for frankenz4DESI.

This module provides a comprehensive configuration system using YACS (Yet Another Configuration System)
to manage all parameters and settings for the FrankenZ photometric redshift estimation algorithm
applied to HSC galaxy data.

The configuration system supports:
- Hierarchical configuration with nested parameter groups
- Configuration file loading from YAML format
- Command-line argument override capabilities
- Default configuration with sensible parameter values
- Parameter validation and type checking

Key Configuration Groups:
- DATA: File paths for model, data, and output locations
- MODEL: Core algorithm parameters (KNN settings, redshift grid, etc.)
- TRANSFORM: Photometric transformation parameters (luptitude, zero points, etc.)
- KDTree: Spatial indexing parameters for nearest neighbor search
- PRIOR: Bayesian prior configuration settings
- ZGRID: Redshift grid parameters for PDF evaluation
- PDF: Probability distribution function output settings

Examples
--------
>>> from frankenz4DESI.config import get_config
>>> from argparse import Namespace
>>> args = Namespace(cfg=None, opts=None, model=None, data=None, output=None)
>>> config = get_config(args)
>>> print(config.MODEL.KTREE)
25

>>> # Override configuration from command line
>>> args = Namespace(
...     cfg=None,
...     opts=['MODEL.KTREE', '30', 'DATA.OUTPUT', './results'],
...     model=None, data=None, output=None
... )
>>> config = get_config(args)
>>> print(config.MODEL.KTREE)
30
"""

import os
import sys
import yaml
import numpy as np
from yacs.config import CfgNode as CN
from .defs import *


_C = CN()

_C.BASE = ['']
_C.VERBOSE = True


_C.DATA = CN()
_C.DATA.MODEL = ''
_C.DATA.DATA = ''
_C.DATA.OUTPUT = ''
_C.DATA.NAME = 'cmodel'


_C.MODEL = CN()
_C.MODEL.KTREE = 25
_C.MODEL.KPOINT = 20
_C.MODEL.ZSMOOTH = 0.01
_C.MODEL.ENABLE_ZERR = False


_C.MODEL.KDTREE = CN()
_C.MODEL.KDTREE.LEAFSIZE = 20
_C.MODEL.KDTREE.COMPACT_NODES = True
_C.MODEL.KDTREE.COPY_DATA = False
_C.MODEL.KDTREE.BALANCED_TREE = True
_C.MODEL.KDTREE.BOXSIZE = None

_C.MODEL.KDTREE.EPS = 1e-3
_C.MODEL.KDTREE.LPNORM = 2
_C.MODEL.KDTREE.DISTANCE_UPPER_BOUND = np.inf


_C.MODEL.PRIOR = CN()
_C.MODEL.PRIOR.TYPE = 'uniform'
_C.MODEL.PRIOR.KTREE = 25
_C.MODEL.PRIOR.KPOINT = 20

_C.MODEL.PRIOR.LEAFSIZE = 20
_C.MODEL.PRIOR.COMPACT_NODES = True
_C.MODEL.PRIOR.COPY_DATA = False
_C.MODEL.PRIOR.BALANCED_TREE = True
_C.MODEL.PRIOR.BOXSIZE = None
_C.MODEL.PRIOR.EPS = 1e-3
_C.MODEL.PRIOR.LPNORM = 2
_C.MODEL.PRIOR.DISTANCE_UPPER_BOUND = np.inf


_C.MODEL.ZGRID = CN()
_C.MODEL.ZGRID.ZSTART = 0
_C.MODEL.ZGRID.ZEND = 7.
_C.MODEL.ZGRID.ZDELTA = 1e-2


_C.MODEL.PDF = CN()
_C.MODEL.PDF.WT_THRESH = 1e-3
_C.MODEL.PDF.CDF_THRESH = 2e-4


_C.TRANSFORM = CN()
_C.TRANSFORM.TYPE = 'luptitude'
_C.TRANSFORM.ZPT = 3630780547.7010174
_C.TRANSFORM.SKYNOISE = [0.01824022, 0.02636513, 0.03169786, 0.06622622, 0.12619147]



def _update_config_from_file(config, cfg_file):
    """
    Update configuration by merging settings from a YAML configuration file.
    
    This function recursively processes YAML configuration files, supporting hierarchical
    configuration inheritance through BASE configuration references. It merges configuration
    settings from the specified file into the existing configuration node.
    
    Parameters
    ----------
    config : yacs.config.CfgNode
        The configuration node to update. This will be modified in-place.
    cfg_file : str
        Path to the YAML configuration file to load and merge.
        
    Notes
    -----
    This function supports configuration inheritance through the BASE key in YAML files,
    allowing configurations to inherit from other configuration files. Each configuration
    file in the inheritance chain is processed and merged in order.
    
    The function automatically freezes the configuration after merging to prevent
    accidental modifications.
    
    Examples
    --------
    >>> config = CN()
    >>> _update_config_from_file(config, 'config.yaml')
    >>> print(config.MODEL.KTREE)
    25
    """
    config.defrost()
    with open(cfg_file, 'r') as f:
        yaml_cfg = yaml.load(f, Loader=yaml.FullLoader)

    for cfg in yaml_cfg.setdefault('BASE', ['']):
        if cfg:
            _update_config_from_file(config, os.path.join(os.path.dirname(cfg_file), cfg))
        sys.stderr.write('=> merge config form {}\n'.format(cfg_file))
        sys.stderr.flush()
        config.merge_from_file(cfg_file)
        config.freeze()
    
def update_config(config, args):
    """
    Update configuration by merging settings from command-line arguments.
    
    This function processes command-line arguments and updates the configuration accordingly.
    It supports three types of configuration updates:
    1. Configuration file loading (via args.cfg)
    2. Command-line option overrides (via args.opts)
    3. Direct argument assignments (via model, data, output attributes)
    
    Parameters
    ----------
    config : yacs.config.CfgNode
        The configuration node to update. This will be modified in-place.
    args : argparse.Namespace or similar
        Command-line arguments containing configuration override options.
        Expected attributes:
        - cfg: Path to YAML configuration file (optional)
        - opts: List of configuration key-value pairs for overrides (optional)
        - model: Model file path (optional)
        - data: Data file path (optional) 
        - output: Output directory path (optional)
        
    Examples
    --------
    >>> from argparse import Namespace
    >>> from frankenz4DESI.config import get_config, _C
    >>> config = _C.clone()
    >>> args = Namespace(
    ...     cfg='config.yaml',
    ...     opts=['MODEL.KTREE', '30'],
    ...     model='model.h5',
    ...     data='data.h5',
    ...     output='./results'
    ... )
    >>> update_config(config, args)
    >>> print(config.MODEL.KTREE)
    30
    """
    if isinstance(args.cfg, str):
        _update_config_from_file(config, args.cfg)
    
    config.defrost()
    if args.opts:
        config.merge_from_list(args.opts)
    
    def _check_args(name):
        if hasattr(args, name) and args.name:
            return True
        return False

    if _check_args('model'):
        config.DATA.MODEL = args.model
    if _check_args('data'):
        config.DATA.DATA = args.data
    if _check_args('output'):
        config.DATA.OUTPUT = args.output
    
    config.freeze()

def get_config(args):
    config = _C.clone()
    update_config(config, args)

    return config


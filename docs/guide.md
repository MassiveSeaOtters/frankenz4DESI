# FrankenZ for HSC Galaxies - User's Guide

## Overview

FrankenZ for HSC Galaxies is a specialized wrapper that applies the FrankenZ photometric redshift algorithm to Hyper Suprime-Cam (HSC) survey data. This system provides robust, Bayesian-based photometric redshift estimation with full probability distribution functions (PDFs) for each galaxy.

## Core Algorithm: FrankenZ

### Algorithm Philosophy

FrankenZ implements a **hierarchical Bayesian inference** approach using **K-Nearest Neighbors (KNN)** for photometric redshift estimation. The core philosophy is:

1. **Discrete Model Library**: Uses a finite set of pre-computed galaxy spectral templates with known redshifts
2. **Nearest Neighbor Matching**: For each observed galaxy, finds the most similar models in the library
3. **Bayesian Inference**: Computes posterior probability distributions over redshift space
4. **Hierarchical Treatment**: Properly handles uncertainties in both data and models

### Mathematical Framework

#### 1. Likelihood Computation
For each galaxy, the log-likelihood is computed as:
```
log L(z) = log P(photometry | model_z)
```
Where the likelihood follows a Gaussian distribution accounting for photometric uncertainties.

#### 2. Prior Construction
Two prior types are implemented:
- **Uniform Prior**: Simple uniform probability across redshift range
- **KNN Prior**: Data-driven prior using nearest neighbor density in photometric space

#### 3. Posterior Computation
```
log P(z | data) ∝ log L(z) + log P(z)
```

#### 4. PDF Generation
Final redshift PDFs are constructed using Gaussian Kernel Density Estimation (KDE):
```
PDF(z) = Σᵢ wᵢ * K(z - zᵢ, σᵢ)
```
Where weights come from the posterior probabilities.

### Key Features

- **Ensemble KDTree**: Uses multiple KDTree instances to handle observational uncertainties
- **Multi-modal PDFs**: Captures multiple redshift solutions when appropriate
- **Quality Metrics**: Provides comprehensive uncertainty quantification
- **Memory Efficient**: Optimized for large datasets

## FrankenZ4DESI Workflow

### Data Preparation

#### Input Format (HDF5)
```python
# Required structure:
file.hdf5
├── a                    # extinction coefficients (array)
├── object_id           # unique identifiers (array)
├── z                   # spectroscopic redshifts (array, training data only)
├── zerr               # spectroscopic redshift errors (array)
├── cmodel/             # photometry measurements
│   ├── flux          # flux in each HSC filter (N_objects × 5)
│   ├── err           # flux errors (N_objects × 5)
│   └── flag          # quality flags (N_objects × 5)
└── [other_photometry_types]/
```

#### HSC Filter Configuration
- **Bands**: HSC-G, HSC-R, HSC-I, HSC-Z, HSC-Y (5 bands)
- **Flux Depths**: Pre-configured 1-sigma depths in μJy
- **Zeropoint**: AB magnitude system (3630780547.7010174 μJy)

### Processing Pipeline

#### 1. Data Loading
```python
from frankenz4DESI.utils import load_hdf5
data = load_hdf5(path, name='cmodel', transform=transform_function)
```

#### 2. Photometric Transformations
Three transformation options:
- **Identity**: Direct flux measurements
- **Magnitude**: Standard AB magnitudes
- **Luptitude**: Asinh magnitudes (recommended for faint sources)

#### 3. KDTree Construction
```python
from frankenz4DESI.utils import construct_KDTree
tree_list = construct_KDTree(flux, err, transform, K=25)
```

#### 4. Model Training/Loading
```python
from frankenz4DESI.model import frankenz4DESIKNN
model = frankenz4DESIKNN(config)
```

#### 5. Prediction
```python
pdfs = model.predict(data['flux'], data['flux_err'], data_mask)
```

### Configuration System

#### YAML Configuration Example
```yaml
DATA:
  MODEL: /path/to/training_data.hdf5
  DATA: /path/to/target_data.hdf5
  OUTPUT: /path/to/output/directory
  NAME: cmodel

MODEL:
  KTREE: 25              # number of KDTree ensembles
  KPOINT: 20            # nearest neighbors per ensemble
  ZSMOOTH: 0.01         # redshift smoothing
  ENABLE_ZERR: false    # use spectroscopic redshift errors

TRANSFORM:
  TYPE: 'luptitude'     # transformation type
  ZPT: 3630780547.7010174
  SKYNOISE: [0.01824022, 0.02636513, 0.03169786, 0.06622622, 0.12619147]

ZGRID:
  ZSTART: 0
  ZEND: 7.0
  ZDELTA: 0.01
```

### Output Format

#### HDF5 Results Structure
```python
output.hdf5
├── model/
│   ├── object_id      # training set IDs
│   ├── flux           # model fluxes
│   ├── err            # model errors
│   ├── z              # model redshifts
│   └── zerr           # model redshift errors
└── result/
    ├── object_id      # target object IDs
    ├── z              # spectroscopic redshifts (if provided)
    ├── pdf            # redshift PDFs (N_objects × N_grid)
    ├── Nneighbors     # number of neighbors found
    ├── neighbors      # neighbor indices
    ├── fit_lnlike     # log-likelihoods
    ├── fit_lnprior    # log-priors
    ├── fit_lnprob     # log-posteriors
    ├── fit_wt         # posterior weights
    ├── fit_Ndim       # effective dimensionality
    ├── fit_chi2       # chi-square values
    ├── fit_lmap       # log maximum a posteriori
    └── fit_levid      # log evidence
```

## Usage Examples

### Command Line Interface
```bash
# Basic usage
python main.py --cfg config.yaml

# Override specific parameters
python main.py --cfg config.yaml --data new_data.hdf5 --output results/

# Command line parameter override
python main.py --cfg config.yaml --opts MODEL.KTREE 30 MODEL.KPOINT 25
```

### Python API
```python
import numpy as np
from frankenz4DESI.config import get_config
from frankenz4DESI.model import frankenz4DESIKNN
from frankenz4DESI.utils import load_hdf5

# Load configuration
config = get_config(args)

# Initialize model
model = frankenz4DESIKNN(config)

# Load data
data = load_hdf5(config.DATA.DATA, name=config.DATA.NAME)

# Predict PDFs
pdfs = model.predict(
    data['flux'], 
    data['flux_err'], 
    np.ones_like(data['flux'], dtype=bool),
    output_path='results.hdf5',
    object_id=data['object_id'],
    z=data['z']
)
```

### Working with Results
```python
import h5py
import numpy as np
import matplotlib.pyplot as plt

# Load results
with h5py.File('results.hdf5', 'r') as f:
    pdfs = np.array(f['result/pdf'])
    object_ids = np.array(f['result/object_id'])
    z_true = np.array(f['result/z'])

# Extract point estimates
from frankenz4DESI.utils import pdfs_summarize

zgrid = np.arange(0, 7, 0.01)
(pmean, _, _, _), (pmed, _, _, _), (pmode, _, _, _), \
(pbest, _, _, _), (_, _, _, _), pmc = pdfs_summarize(pdfs, zgrid)

# Plot individual PDFs
plt.figure(figsize=(12, 8))
for i in range(25):
    plt.subplot(5, 5, i+1)
    plt.plot(zgrid, pdfs[i])
    plt.axvline(z_true[i], color='red', linestyle='--', alpha=0.7)
    plt.title(f'Object {object_ids[i]}')
    plt.xlabel('Redshift')
    plt.ylabel('PDF')
plt.tight_layout()
plt.show()
```

## Performance Considerations

### Computational Complexity
- **KDTree Construction**: O(N log N) per ensemble
- **Nearest Neighbor Search**: O(log N) per query
- **Overall Scaling**: Approximately O(N_objects × K × log N_models)

### Memory Usage
- **Model Storage**: ~100 MB per 100K training objects
- **KDTree Memory**: ~3× model size (multiple ensembles)
- **Result Storage**: ~10 MB per 10K target objects

### Optimization Tips
1. **Reduce KTREE** for faster processing with minimal accuracy loss
2. **Batch Processing** for very large datasets
3. **Use Luptitude** transformation for faint sources
4. **Adjust ZGRID** resolution based on required precision

## Quality Assessment

### Available Metrics
- **Point Estimates**: mean, median, mode, "best" estimator
- **Uncertainties**: standard deviations, confidence intervals
- **Quality Flags**: effective dimensionality, chi-square values
- **PDF Properties**: number of peaks, entropy, etc.

### Validation Methods
```python
# Statistical validation
from frankenz4DESI.utils import pdfs_summarize

# Compute summary statistics
results = pdfs_summarize(pdfs, zgrid)
z_median = results[1][0]  # median estimates

# Compute accuracy metrics
z_spec = data['z']  # spectroscopic redshifts
bias = np.median(z_median - z_spec)
scatter = np.median(np.abs(z_median - z_spec) * 1.4826)
outlier_rate = np.sum(np.abs(z_median - z_spec) > 0.15 * (1 + z_spec)) / len(z_spec)

print(f"Bias: {bias:.4f}")
print(f"Scatter: {scatter:.4f}")
print(f"Outlier Rate: {outlier_rate:.1%}")
```

## Troubleshooting

### Common Issues

#### Import Errors
- Ensure `frankenz` package is installed: `pip install -e frankenz/`
- Check Python path and environment

#### Memory Issues
- Reduce `KTREE` parameter (try 10-15)
- Process data in smaller batches
- Use 32-bit floats instead of 64-bit

#### Slow Performance
- Increase `LEAFSIZE` in KDTree configuration
- Use luptitude transformation for better separability
- Consider reducing redshift grid resolution

#### Poor Results
- Check data quality flags
- Verify photometric calibration
- Ensure sufficient training data coverage
- Consider different prior types

### Getting Help
1. Check the tutorial notebook: `tutorial.ipynb`
2. Review configuration examples
3. Examine output quality metrics
4. Validate with spectroscopic subsample

## Advanced Topics

### Custom Transformations
```python
def custom_transform(flux, err):
    # Implement custom photometric transformation
    return transformed_flux, transformed_err

# Use in configuration
TRANSFORM:
  TYPE: 'custom'
```

### Hierarchical Priors
```python
# Configure KNN-based prior
MODEL:
  PRIOR:
    TYPE: 'knn'
    KTREE: 25
    KPOINT: 20
```

### Parallel Processing
```python
# Process in parallel chunks
def process_batch(data_chunk):
    return model.predict(data_chunk['flux'], data_chunk['flux_err'], data_chunk['mask'])

# Use multiprocessing
from multiprocessing import Pool
with Pool() as pool:
    results = pool.map(process_batch, data_batches)
```

This guide provides a comprehensive foundation for using FrankenZ with HSC galaxy data. For specific technical details, refer to the individual module docstrings and the configuration file documentation.
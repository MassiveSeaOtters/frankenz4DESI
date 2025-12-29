# Installation Guide for frankenz4DESI

## Overview
This project applies the FrankenZ photometric redshift algorithm to HSC (Hyper Suprime-Cam) galaxy data. The main dependency is the `frankenz` package which needs to be installed manually.

## Prerequisites
- Python 3.10+
- Git

## Installation Steps

### 1. Install Core Dependencies
```bash
pip install -r requirements.txt
```

### 2. Install FrankenZ (Manual Installation Required)
```bash
# Clone the frankenz repository
git clone https://github.com/joshspeagle/frankenz.git
cd frankenz

# Install in development mode
pip install -e .

# Return to the main project directory
cd ../frankenz4DESI
```

### 3. Install the Main Package
```bash
# Install frankenz4DESI in development mode
pip install -e .
```

## Testing the Installation

Run the tutorial to verify everything works:
```bash
jupyter notebook tutorial.ipynb
```

Or test the command-line interface:
```bash
python main.py --cfg example/example.yaml
```

## HSC Data Format

The system expects HDF5 files with the following structure:
```
file.hdf5
├── a                    # extinction coefficients
├── object_id           # unique identifiers
├── z                   # spectroscopic redshifts (for training data)
├── zerr               # spectroscopic redshift errors
├── cmodel/
│   ├── flux          # flux measurements in each filter
│   ├── err           # flux errors
│   └── flag          # quality flags
└── [other_photometry_types]/
```

### HSC Filter Configuration
The system is pre-configured for HSC's 5 bands:
- HSC-G, HSC-R, HSC-I, HSC-Z, HSC-Y
- Uses AB magnitude system with proper zeropoints
- Includes luptitude (asinh magnitude) transformations for better handling of faint sources

## Configuration

Edit the YAML configuration files to match your data paths and parameters:
```yaml
DATA:
  MODEL: /path/to/training/data.hdf5
  DATA: /path/to/target/data.hdf5
  OUTPUT: /path/to/output/directory
  NAME: cmodel

MODEL:
  KTREE: 25              # number of KDTree ensembles
  KPOINT: 20            # number of nearest neighbors
  ZSMOOTH: 0.01         # redshift smoothing parameter
```

## Troubleshooting

### ImportError: No module named 'frankenz'
- Ensure you completed step 2 (manual frankenz installation)
- Check that you're in the correct directory when running pip install

### Missing HDF5 Data
- The tutorial downloads sample data automatically
- For your own HSC data, ensure it matches the expected format

### Memory Issues
- Large datasets may require adjusting `KTREE` and `KPOINT` parameters
- Consider processing data in smaller batches
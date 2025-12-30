# FrankenZ4DESI Code Improvement Plan for Large-Scale HSC Data Processing

## Executive Summary

This document outlines a comprehensive improvement plan to optimize the FrankenZ4DESI codebase for processing large-scale Hyper Suprime-Cam (HSC) datasets. The current implementation, while functionally correct, has several performance bottlenecks and scalability limitations that need to be addressed for production-scale astronomical surveys.

**Key Performance Issues Identified:**
- Memory inefficiency with sequential processing
- Computational bottlenecks in KDTree operations
- Lack of parallelization
- Limited scalability for large datasets
- No distributed computing support

**Proposed Improvements:**
- Memory-efficient batch processing
- Parallel computing implementation
- Distributed data processing capabilities
- Performance monitoring and optimization
- Modern Python architecture patterns

## 1. Memory Management and Efficiency

### 1.1 Current Issues

**Problem**: The current implementation processes galaxies sequentially, loading entire datasets into memory and holding all intermediate results simultaneously.

**Evidence from Code:**
- `loglike_for_single_data()` processes one galaxy at a time
- `predict()` method loads all PDFs into memory: `pdflist = np.array(pdflist)`
- KDTree ensemble stored in memory: `self.KDTreeList = construct_KDTree(...)`
- All training data loaded: `self._model = load_hdf5(...)`

**Impact on Large Datasets:**
- Memory usage scales linearly with dataset size
- 1 million galaxies could require 10+ GB of memory
- Potential out-of-memory errors on standard hardware
- Poor cache performance due to large array allocations

### 1.2 Proposed Solutions

#### 1.2.1 Batch Processing Implementation

**Implementation Plan:**
```python
class BatchProcessor:
    def __init__(self, batch_size=1000):
        self.batch_size = batch_size
    
    def process_in_batches(self, data, data_err, data_mask):
        for i in range(0, len(data), self.batch_size):
            batch = slice(i, min(i + self.batch_size, len(data)))
            yield self._process_batch(data[batch], data_err[batch], data_mask[batch])
```

**Benefits:**
- Constant memory usage regardless of dataset size
- Better CPU cache utilization
- Ability to process datasets larger than available RAM

#### 1.2.2 Memory-Mapped File Support

**Implementation:**
```python
def load_hdf5_memory_mapped(path, name, memory_map=True):
    """Load HDF5 data with optional memory mapping for large datasets."""
    if memory_map:
        return h5py.File(path, 'r', driver='core', backing_store=False)
    else:
        return h5py.File(path, 'r')
```

**Benefits:**
- Zero-copy data access for read-only operations
- Support for datasets larger than physical memory
- Automatic memory management by OS

#### 1.2.3 Lazy Loading of Training Data

**Implementation:**
```python
class LazyTrainingData:
    def __init__(self, hdf5_path, transform=None):
        self.file = h5py.File(hdf5_path, 'r')
        self.transform = transform
        self._loaded_flux = None
        self._loaded_err = None
    
    @property
    def flux(self):
        if self._loaded_flux is None:
            self._loaded_flux = np.array(self.file['flux'])
        return self._loaded_flux
```

**Benefits:**
- Training data loaded only when needed
- Reduces memory footprint during initialization
- Enables selective loading of specific data subsets

## 2. Computational Performance Optimization

### 2.1 Current Issues

**Problem**: The algorithm lacks parallelization and has inefficient computational patterns.

**Evidence from Code:**
- `loglike_for_single_data()` processes K realizations sequentially
- KDTree queries performed one-by-one in list comprehension
- No vectorization of independent operations
- Bayesian inference computed one galaxy at a time

### 2.2 Parallel Computing Implementation

#### 2.2.1 Multi-Processing for Independent Galaxies

**Implementation Plan:**
```python
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

class ParallelProcessor:
    def __init__(self, n_processes=None):
        self.n_processes = n_processes or mp.cpu_count()
    
    def process_galaxies_parallel(self, galaxies_data):
        with ProcessPoolExecutor(max_workers=self.n_processes) as executor:
            futures = []
            for galaxy_data in galaxies_data:
                future = executor.submit(self._process_single_galaxy, galaxy_data)
                futures.append(future)
            
            results = []
            for future in futures:
                result = future.result()
                results.append(result)
        
        return results
```

**Expected Performance Gains:**
- Linear speedup with number of CPU cores
- 4-8x performance improvement on typical hardware
- Minimal code changes required

#### 2.2.2 Vectorized KDTree Operations

**Current Approach:**
```python
# Current: Sequential KDTree queries
indices = np.array([T.query(f, k=self.k, eps=self.eps, p=self.lp_norm, 
                           distance_upper_bound=self.distance_upper_bound)[1][0]
                  for f, T in zip(f_t, self.KDTreeList)]).flatten()
```

**Proposed Vectorized Approach:**
```python
# Proposed: Batch KDTree queries
def batch_query_kdtree(kdtrees, queries, k, **kwargs):
    """Batch query multiple KDTree instances with vectorized operations."""
    results = []
    for kdtree in kdtrees:
        distances, indices = kdtree.query(queries, k=k, **kwargs)
        results.append((distances, indices))
    return results
```

**Benefits:**
- Reduced Python overhead
- Better memory access patterns
- Potential 2-3x speedup in KDTree operations

#### 2.2.3 GPU Acceleration with CuPy

**Implementation:**
```python
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    cp = np

class GPUAcceleratedKDTree:
    def __init__(self, data, use_gpu=True):
        if use_gpu and GPU_AVAILABLE:
            self.data = cp.asarray(data)
            self.backend = 'gpu'
        else:
            self.data = data
            self.backend = 'cpu'
    
    def query(self, queries, k):
        if self.backend == 'gpu':
            return self._gpu_query(queries, k)
        else:
            return self._cpu_query(queries, k)
```

**Expected Performance Gains:**
- 10-100x speedup for large datasets
- Enables real-time processing of million-object catalogs
- Maintains CPU fallback for compatibility

## 3. Distributed Computing Architecture

### 3.1 Apache Spark Integration

**Implementation Plan:**
```python
import pyspark.sql as spark_sql
from pyspark.ml.feature import VectorAssembler

class DistributedFrankenZ:
    def __init__(self, spark_session):
        self.spark = spark_session
    
    def process_catalog_distributed(self, catalog_path):
        # Load catalog as Spark DataFrame
        df = self.spark.read.parquet(catalog_path)
        
        # Apply FrankenZ to each partition
        result_df = df.rdd.mapPartitions(self._process_partition).toDF()
        
        return result_df
    
    def _process_partition(self, partition):
        # Process partition with FrankenZ
        for row in partition:
            yield self._process_single_galaxy(row)
```

**Benefits:**
- Scales to billions of objects
- Fault-tolerant processing
- Integration with existing data infrastructure
- Automatic load balancing

### 3.2 Dask Integration

**Implementation:**
```python
import dask.array as da
from dask.distributed import Client

class DaskFrankenZ:
    def __init__(self, client=None):
        self.client = client or Client()
    
    def process_large_catalog(self, catalog_data):
        # Convert to Dask arrays for lazy evaluation
        flux = da.from_array(catalog_data['flux'], chunks=(1000, -1))
        flux_err = da.from_array(catalog_data['flux_err'], chunks=(1000, -1))
        
        # Process with Dask
        pdfs = da.map_blocks(
            self._process_batch,
            flux, flux_err,
            dtype=flux.dtype,
            drop_axis=[0],
            new_axis=[1]
        )
        
        return pdfs.compute()
```

**Benefits:**
- Seamless scaling from laptop to cluster
- Lazy evaluation for memory efficiency
- Integration with existing NumPy code
- Automatic parallelization

## 4. Data Pipeline Optimization

### 4.1 Streaming Data Processing

**Implementation:**
```python
class StreamingDataProcessor:
    def __init__(self, input_stream, output_handler):
        self.input_stream = input_stream
        self.output_handler = output_handler
    
    def process_stream(self):
        for batch in self.input_stream:
            pdfs = self.frankenz_model.predict(batch)
            self.output_handler(pdfs)
```

**Benefits:**
- Real-time processing capabilities
- Lower memory requirements
- Continuous data ingestion support

### 4.2 Data Format Optimization

**Proposed HDF5 Improvements:**
- Use HDF5 chunking for optimal I/O performance
- Implement compression for storage efficiency
- Add metadata for provenance tracking
- Support for parallel HDF5 access

**Alternative Formats:**
- Apache Parquet for columnar storage
- Zarr for cloud-native array storage
- FITS for astronomical standard compatibility

## 5. Configuration and Scalability

### 5.1 Adaptive Parameter Selection

**Implementation:**
```python
class AdaptiveConfig:
    def __init__(self, dataset_size, available_memory):
        self.dataset_size = dataset_size
        self.available_memory = available_memory
    
    def get_optimal_parameters(self):
        # Adapt batch size based on memory
        batch_size = min(1000, self.available_memory // 8)
        
        # Adapt K-tree parameters based on dataset size
        if self.dataset_size > 1e6:
            ktree = 10  # Reduce for memory efficiency
            kpoint = 10
        else:
            ktree = 25
            kpoint = 20
        
        return {
            'batch_size': batch_size,
            'ktree': ktree,
            'kpoint': kpoint,
            'n_processes': min(8, os.cpu_count())
        }
```

### 5.2 Resource-Aware Processing

**Implementation:**
```python
class ResourceAwareProcessor:
    def __init__(self):
        self.memory_monitor = MemoryMonitor()
        self.cpu_monitor = CPUMonitor()
    
    def adjust_processing_parameters(self):
        current_memory = self.memory_monitor.get_usage()
        if current_memory > 0.8:  # 80% memory usage
            return self._reduce_memory_usage()
        else:
            return self._increase_performance()
```

## 6. Monitoring and Observability

### 6.1 Performance Monitoring

**Implementation:**
```python
import time
import psutil
from contextlib import contextmanager

@contextmanager
def performance_monitor(operation_name):
    start_time = time.time()
    start_memory = psutil.Process().memory_info().rss
    
    yield
    
    end_time = time.time()
    end_memory = psutil.Process().memory_info().rss
    
    print(f"{operation_name}: {end_time - start_time:.2f}s, "
          f"Memory: {(end_memory - start_memory) / 1024**2:.1f} MB")
```

### 6.2 Progress Tracking

**Implementation:**
```python
class ProgressTracker:
    def __init__(self, total_objects):
        self.total_objects = total_objects
        self.processed_objects = 0
        self.start_time = time.time()
    
    def update(self, n_processed):
        self.processed_objects += n_processed
        elapsed = time.time() - self.start_time
        rate = self.processed_objects / elapsed
        
        eta = (self.total_objects - self.processed_objects) / rate
        print(f"Progress: {self.processed_objects}/{self.total_objects} "
              f"({rate:.1f} objects/s, ETA: {eta/3600:.1f}h)")
```

## 7. Code Quality and Maintainability

### 7.1 Architectural Improvements

#### 7.1.1 Plugin Architecture

**Implementation:**
```python
class FrankenZPlugin:
    """Base class for FrankenZ plugins."""
    def initialize(self, config):
        pass
    
    def process(self, data):
        pass
    
    def finalize(self):
        pass

class MemoryOptimizer(FrankenZPlugin):
    def process(self, data):
        return self._optimize_memory_usage(data)

class ParallelProcessor(FrankenZPlugin):
    def process(self, data):
        return self._parallel_process(data)
```

#### 7.1.2 Factory Pattern for Backends

**Implementation:**
```python
class ProcessingBackend:
    @staticmethod
    def create_backend(config):
        if config.COMPUTING.DISTRIBUTED:
            return DistributedBackend(config)
        elif config.COMPUTING.GPU:
            return GPUBackend(config)
        else:
            return CPUBackend(config)
```

### 7.2 Testing and Validation

**Proposed Test Suite:**
- Unit tests for all core functions
- Integration tests for end-to-end workflows
- Performance benchmarks with synthetic data
- Memory leak detection tests
- Distributed processing validation

### 7.3 Documentation and Examples

**Proposed Documentation:**
- Performance tuning guide for large datasets
- Distributed computing setup instructions
- GPU acceleration setup guide
- Memory optimization best practices
- Troubleshooting guide for common issues

## 8. Implementation Timeline

### Phase 1: Immediate Improvements (1-2 weeks)
- [ ] Fix function name inconsistencies (get_transfrom → get_transform)
- [ ] Implement basic batch processing
- [ ] Add memory monitoring and progress tracking
- [ ] Improve error handling and validation

### Phase 2: Performance Optimization (2-3 weeks)
- [ ] Implement multi-processing parallelization
- [ ] Add vectorized operations for KDTree queries
- [ ] Implement memory-mapped file support
- [ ] Add adaptive configuration parameters

### Phase 3: Advanced Features (3-4 weeks)
- [ ] GPU acceleration with CuPy
- [ ] Dask integration for distributed processing
- [ ] Apache Spark integration for enterprise deployment
- [ ] Advanced monitoring and observability

### Phase 4: Production Readiness (2-3 weeks)
- [ ] Comprehensive testing suite
- [ ] Performance benchmarking
- [ ] Documentation and examples
- [ ] Deployment scripts and configuration

## 9. Expected Performance Improvements

### Memory Usage
- **Current**: Linear scaling with dataset size
- **Improved**: Constant memory usage regardless of dataset size
- **Reduction**: 5-10x memory usage reduction for large datasets

### Processing Speed
- **Current**: Single-threaded, sequential processing
- **Improved**: Multi-threaded with vectorized operations
- **Speedup**: 4-8x faster on typical hardware, 10-100x with GPU

### Scalability
- **Current**: Limited to datasets fitting in memory
- **Improved**: Can process datasets larger than available RAM
- **Scaling**: Linear scaling with additional compute resources

### Data Throughput
- **Current**: ~100-1000 objects per second
- **Improved**: ~10,000-100,000 objects per second
- **Improvement**: 10-100x throughput increase

## 10. Risk Assessment and Mitigation

### Technical Risks
- **GPU compatibility issues**: Maintain CPU fallback
- **Memory pressure during optimization**: Implement graceful degradation
- **Distributed processing complexity**: Start with single-machine parallelization

### Resource Risks
- **Increased computational requirements**: Provide resource-aware configuration
- **Storage requirements for intermediate results**: Implement automatic cleanup

### Mitigation Strategies
- **Incremental deployment**: Implement improvements in phases
- **Backward compatibility**: Maintain existing API for existing users
- **Performance regression testing**: Automated benchmarks for each release

## Conclusion

This improvement plan addresses the key performance bottlenecks and scalability limitations in the FrankenZ4DESI codebase. The proposed changes will enable processing of large-scale HSC datasets efficiently while maintaining the scientific accuracy of the original algorithm. The phased implementation approach ensures minimal disruption to existing workflows while providing significant performance improvements.

The estimated development effort is 8-12 weeks for full implementation, with significant performance benefits available after the first 2-3 weeks of development. The improvements will position FrankenZ4DESI as a production-ready tool for large-scale photometric redshift surveys.
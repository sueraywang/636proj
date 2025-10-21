import numpy as np
import torch
from tqdm.auto import tqdm
import pickle
import os
from itertools import combinations, product
import cvxpy as cp
import time
import warnings
from datetime import datetime
from multiprocessing import Pool, cpu_count, Manager
import psutil
import gc
warnings.filterwarnings('ignore')

np.random.seed(42)
torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =============================================================================
# MEMORY SAFETY CONFIGURATION
# =============================================================================
# Maximum memory usage allowed (% of total RAM)
MAX_MEMORY_PERCENT = 75  # Will stop if exceeds 75% of total RAM

# Starting number of workers (will auto-adjust based on memory)
INITIAL_WORKERS = min(4, max(1, cpu_count() - 1))

# Minimum workers to use (won't go below this)
MIN_WORKERS = 1

# Memory check interval (check every N batches)
MEMORY_CHECK_INTERVAL = 5

# =============================================================================
# CONFIGURATION
# =============================================================================
CONFIGS = [
    (9, 4, 2), (9, 4, 3), (9, 4, 4), (9, 4, 5),
    (9, 5, 2), (9, 5, 3), (9, 5, 4),
    (9, 6, 2), (9, 6, 3)
]

TRAINING_SAMPLES = {
    (9, 4, 2): 5000,
    (9, 4, 3): 5000,
    (9, 4, 4): 5000,
    (9, 4, 5): 5000,
    (9, 5, 2): 6500,
    (9, 5, 3): 6500,
    (9, 5, 4): 6500,
    (9, 6, 2): 10000,
    (9, 6, 3): 10000,
}

CHECKPOINT_DIR = 'checkpoints'
CHECKPOINT_INTERVAL = 100

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# =============================================================================
# MEMORY MONITORING
# =============================================================================
class MemoryMonitor:
    """Monitor system memory usage and track statistics."""
    
    def __init__(self, max_percent=75):
        self.max_percent = max_percent
        self.measurements = []
        self.warnings_issued = 0
        
    def get_memory_info(self):
        """Get current memory usage information."""
        mem = psutil.virtual_memory()
        process = psutil.Process(os.getpid())
        process_mem = process.memory_info().rss / (1024**3)  # GB
        
        return {
            'total_gb': mem.total / (1024**3),
            'available_gb': mem.available / (1024**3),
            'used_percent': mem.percent,
            'process_gb': process_mem,
        }
    
    def check_memory(self, current_workers):
        """Check if memory usage is safe. Returns (is_safe, recommended_workers)."""
        info = self.get_memory_info()
        self.measurements.append(info)
        
        is_safe = info['used_percent'] < self.max_percent
        
        if not is_safe:
            self.warnings_issued += 1
            # Reduce workers by 1 or half, whichever is more conservative
            recommended = max(MIN_WORKERS, min(current_workers - 1, current_workers // 2))
        else:
            # Memory is fine, keep current workers
            recommended = current_workers
            
        return is_safe, recommended, info
    
    def print_stats(self):
        """Print memory usage statistics."""
        if not self.measurements:
            return
            
        used_percents = [m['used_percent'] for m in self.measurements]
        process_mems = [m['process_gb'] for m in self.measurements]
        
        print(f"\n{'='*70}")
        print("MEMORY USAGE STATISTICS")
        print(f"{'='*70}")
        print(f"Memory usage range: {min(used_percents):.1f}% - {max(used_percents):.1f}%")
        print(f"Average memory usage: {np.mean(used_percents):.1f}%")
        print(f"Peak process memory: {max(process_mems):.2f} GB")
        print(f"Average process memory: {np.mean(process_mems):.2f} GB")
        print(f"Memory warnings issued: {self.warnings_issued}")
        print(f"{'='*70}")

# =============================================================================
# TUPLE CACHING
# =============================================================================
def precompute_tuples(n, m):
    """Pre-compute all valid tuple configurations for given n, m."""
    if m == 0:
        return []
        
    n_range = list(range(n))
    tuples_cache = []
    
    for a in n_range:
        for b in n_range:
            if b == a:
                continue
            
            remaining = [i for i in n_range if i != a and i != b]
            
            if len(remaining) < m - 1:
                continue
            
            for X_tuple in combinations(remaining, m - 1):
                X = list(X_tuple)
                Y = [i for i in remaining if i not in X]
                
                X_sorted = sorted(X)
                Y_sorted = sorted(Y)
                
                for epsilon_tuple in product([-1, 1], repeat=m):
                    epsilon = list(epsilon_tuple)
                    tuples_cache.append((a, b, X_sorted, Y_sorted, epsilon))
    
    return tuples_cache

TUPLES_CACHE = {}

def get_tuples_cache(n, m):
    """Get or create cached tuples for (n, m)."""
    if (n, m) not in TUPLES_CACHE:
        TUPLES_CACHE[(n, m)] = precompute_tuples(n, m)
    return TUPLES_CACHE[(n, m)]

# =============================================================================
# LP SOLVER
# =============================================================================
def compute_mheight_lp_optimized(G, m, n, k):
    """Optimized m-height computation with cached tuples."""
    if m == 0:
        return 1.0
    
    max_height = 1.0
    tuples_cache = get_tuples_cache(n, m)
    
    for a, b, X_sorted, Y_sorted, epsilon in tuples_cache:
        try:
            u = cp.Variable(k)
            
            G_a = G[:, a]
            G_b = G[:, b]
            
            objective = cp.Maximize(epsilon[0] * G_a @ u)
            
            constraints = []
            
            for idx, j in enumerate(X_sorted, 1):
                s_j = epsilon[idx]
                G_j = G[:, j]
                constraints.append((s_j * G_j - epsilon[0] * G_a) @ u <= 0)
                constraints.append((-s_j * G_j) @ u <= -1)
            
            constraints.append(G_b @ u == 1)
            
            for j in Y_sorted:
                G_j = G[:, j]
                constraints.append(G_j @ u <= 1)
                constraints.append(-G_j @ u <= 1)
            
            prob = cp.Problem(objective, constraints)
            prob.solve(
                solver=cp.SCS, 
                verbose=False, 
                max_iters=1500, 
                eps=1e-3,
                acceleration_lookback=0,
                normalize=True,
                scale=1.0
            )
            
            if prob.status in ['optimal', 'optimal_inaccurate']:
                if prob.value is not None and prob.value > max_height:
                    max_height = prob.value
                    
        except Exception:
            continue
    
    return max(max_height, 1.0)

def generate_systematic_matrix(k, n, seed=None):
    """Generate random systematic generator matrix with optional seed."""
    if seed is not None:
        rng = np.random.RandomState(seed)
        P = rng.uniform(-100, 100, (k, n-k))
    else:
        P = np.random.uniform(-100, 100, (k, n-k))
    G = np.hstack([np.eye(k), P])
    return G, P

# =============================================================================
# CHECKPOINT MANAGEMENT
# =============================================================================
def save_checkpoint(n, k, m, X_data, y_data, sample_idx):
    """Save checkpoint to disk."""
    checkpoint_file = f"{CHECKPOINT_DIR}/checkpoint_{n}_{k}_{m}.pkl"
    checkpoint = {
        'X': np.array(X_data),
        'y': np.array(y_data),
        'sample_idx': sample_idx,
        'timestamp': datetime.now().isoformat()
    }
    with open(checkpoint_file, 'wb') as f:
        pickle.dump(checkpoint, f)

def load_checkpoint(n, k, m):
    """Load checkpoint from disk if exists."""
    checkpoint_file = f"{CHECKPOINT_DIR}/checkpoint_{n}_{k}_{m}.pkl"
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, 'rb') as f:
            checkpoint = pickle.load(f)
        return checkpoint['X'], checkpoint['y'], checkpoint['sample_idx']
    return None, None, 0

# =============================================================================
# PARALLEL PROCESSING WITH MEMORY MONITORING
# =============================================================================
def process_single_sample(args):
    """Process a single sample - designed for parallel execution."""
    seed, n, k, m = args
    
    # Ensure cache is available in this worker
    _ = get_tuples_cache(n, m)
    
    G, P = generate_systematic_matrix(k, n, seed=seed)
    mheight = compute_mheight_lp_optimized(G, m, n, k)
    
    if np.isfinite(mheight) and mheight >= 1.0:
        return (P, mheight, True)
    else:
        return (None, None, False)

def generate_dataset_parallel_safe(n, k, m, num_samples):
    """
    Generate dataset using parallel processing with memory monitoring.
    Automatically adjusts number of workers based on memory usage.
    """
    print(f"\n{'='*70}")
    print(f"Generating data for (n={n}, k={k}, m={m})")
    print(f"Target: {num_samples} samples")
    print(f"{'='*70}")
    
    # Initialize memory monitor
    memory_monitor = MemoryMonitor(max_percent=MAX_MEMORY_PERCENT)
    
    # Try to load checkpoint
    X_checkpoint, y_checkpoint, start_idx = load_checkpoint(n, k, m)
    
    if X_checkpoint is not None:
        X_data = X_checkpoint.tolist()
        y_data = y_checkpoint.tolist()
        print(f"✓ Resumed from checkpoint: {start_idx}/{num_samples} samples completed")
    else:
        X_data = []
        y_data = []
        start_idx = 0
        print(f"Starting fresh generation...")
    
    # Pre-cache tuples
    print(f"Pre-computing tuple cache for (n={n}, m={m})...", end=" ", flush=True)
    cache = get_tuples_cache(n, m)
    print(f"{len(cache)} configurations")
    
    # Check initial memory
    initial_mem = memory_monitor.get_memory_info()
    print(f"Initial memory: {initial_mem['used_percent']:.1f}% used, {initial_mem['available_gb']:.1f} GB available")
    
    start_time = time.time()
    samples_generated = 0
    
    # Dynamic worker count
    current_workers = INITIAL_WORKERS
    print(f"Starting with {current_workers} workers")
    print(f"Note: Progress updates after each batch completes (~{current_workers * 10} samples)\n")
    
    pbar = tqdm(total=num_samples - start_idx, initial=0, desc="Generating",
                smoothing=0.1, mininterval=0.5)  # Update at least every 0.5 seconds
    
    base_seed = 42 + hash((n, k, m)) % 100000
    attempt = 0
    batch_count = 0
    
    while len(y_data) < num_samples:
        # Smaller batch size for more frequent updates (10 samples per worker instead of 15)
        batch_size = current_workers * 10
        batch_size_actual = min(batch_size, (num_samples - len(y_data)) * 3)
        seeds = [(base_seed + start_idx * 10000 + attempt + i, n, k, m) 
                 for i in range(batch_size_actual)]
        
        # Process batch
        try:
            with Pool(current_workers) as pool:
                results = pool.map(process_single_sample, seeds)
        except Exception as e:
            print(f"\n⚠ Pool error: {e}")
            print("Switching to sequential mode for this batch...")
            results = [process_single_sample(seed) for seed in seeds]
        
        # Collect valid results
        valid_count = 0
        for P, mheight, valid in results:
            if valid and len(y_data) < num_samples:
                X_data.append(P)
                y_data.append(mheight)
                samples_generated += 1
                valid_count += 1
                
                # Save checkpoint periodically
                if len(y_data) % CHECKPOINT_INTERVAL == 0:
                    save_checkpoint(n, k, m, X_data, y_data, len(y_data))
        
        # Update progress bar once per batch (more efficient)
        if valid_count > 0:
            pbar.update(valid_count)
            
            elapsed = time.time() - start_time
            if samples_generated > 0:
                time_per_sample = elapsed / samples_generated
                remaining_samples = num_samples - len(y_data)
                eta_seconds = time_per_sample * remaining_samples
                eta_minutes = eta_seconds / 60
                
                # Get current memory
                mem_info = memory_monitor.get_memory_info()
                
                pbar.set_postfix({
                    'ETA': f'{eta_minutes:.1f}min',
                    'Rate': f'{time_per_sample:.2f}s/smp',
                    'Workers': current_workers,
                    'RAM': f'{mem_info["used_percent"]:.0f}%'
                })
                pbar.refresh()  # Force refresh display
        
        attempt += batch_size_actual
        batch_count += 1
        
        # Check memory periodically and adjust workers
        if batch_count % MEMORY_CHECK_INTERVAL == 0:
            is_safe, recommended_workers, mem_info = memory_monitor.check_memory(current_workers)
            
            if not is_safe:
                print(f"\n⚠ MEMORY WARNING: {mem_info['used_percent']:.1f}% used (max {MAX_MEMORY_PERCENT}%)")
                print(f"  Reducing workers: {current_workers} → {recommended_workers}")
                current_workers = recommended_workers
                
                # Force garbage collection
                gc.collect()
                
                # Brief pause to let system stabilize
                time.sleep(2)
            
            elif recommended_workers > current_workers and mem_info['used_percent'] < MAX_MEMORY_PERCENT - 10:
                # Memory is comfortable, could increase workers
                new_workers = min(current_workers + 1, INITIAL_WORKERS)
                if new_workers > current_workers:
                    print(f"\n✓ Memory comfortable ({mem_info['used_percent']:.1f}%), increasing workers: {current_workers} → {new_workers}")
                    current_workers = new_workers
    
    pbar.close()
    
    X = np.array(X_data)
    y = np.array(y_data)
    
    # Save final checkpoint
    save_checkpoint(n, k, m, X_data, y_data, len(y_data))
    
    # Statistics
    elapsed_total = time.time() - start_time
    print(f"\n✓ Generation complete!")
    print(f"  Samples: {len(y)}")
    print(f"  m-height range: [{y.min():.3f}, {y.max():.3f}]")
    print(f"  Mean: {y.mean():.3f}, Std: {y.std():.3f}")
    print(f"  Time: {elapsed_total/60:.1f} minutes ({elapsed_total/len(y):.2f}s per sample)")
    
    # Print memory statistics
    memory_monitor.print_stats()
    
    return X, y

# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == '__main__':
    # Print startup information
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    print(f"\n{'='*70}")
    print("MEMORY SAFETY SETTINGS")
    print(f"{'='*70}")
    print(f"Max allowed memory usage: {MAX_MEMORY_PERCENT}% of total RAM")
    print(f"Total system RAM: {psutil.virtual_memory().total / (1024**3):.1f} GB")
    print(f"Available RAM: {psutil.virtual_memory().available / (1024**3):.1f} GB")
    print(f"Initial workers: {INITIAL_WORKERS}")
    print(f"Will auto-adjust workers if memory exceeds threshold")
    print(f"{'='*70}\n")
    
    print(f"Configurations: {len(CONFIGS)}")
    print(f"Total training samples to generate: {sum(TRAINING_SAMPLES.values()):,}")
    print(f"Training sizes per configuration:")
    for config in CONFIGS:
        print(f"  {config}: {TRAINING_SAMPLES[config]:,} samples")
    print()
    
    datasets = {}
    
    overall_start = time.time()
    print(f"Starting data generation at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    for idx, (n, k, m) in enumerate(CONFIGS, 1):
        num_samples = TRAINING_SAMPLES[(n, k, m)]
        print(f"\n[{idx}/{len(CONFIGS)}] Configuration ({n}, {k}, {m})")
        
        try:
            X, y = generate_dataset_parallel_safe(n, k, m, num_samples)
            datasets[(n, k, m)] = (X, y)
        except KeyboardInterrupt:
            print("\n\n⚠ Interrupted by user. Saving progress...")
            break
        except Exception as e:
            print(f"\n❌ Error processing configuration ({n}, {k}, {m}): {e}")
            print("Skipping to next configuration...")
            continue
        
        # Clear cache after each config to free memory
        if (n, k, m) in TUPLES_CACHE:
            del TUPLES_CACHE[(n, k, m)]
        gc.collect()
    
    # Save all datasets
    if datasets:
        print(f"\n{'='*70}")
        print("Saving complete dataset collection...")
        with open('mheight_datasets_complete.pkl', 'wb') as f:
            pickle.dump(datasets, f)
        
        overall_time = time.time() - overall_start
        print(f"\n✓ DATA GENERATION COMPLETE!")
        print(f"  Total time: {overall_time/3600:.2f} hours")
        print(f"  Total samples: {sum(len(y) for X, y in datasets.values()):,}")
        print(f"  Saved to: mheight_datasets_complete.pkl")
        print(f"  Checkpoints in: {CHECKPOINT_DIR}/")
        print(f"  Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
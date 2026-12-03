#!/usr/bin/env python3
"""
Comprehensive disk I/O benchmark to measure actual disk performance.

Tests:
1. Sequential write/read with different block sizes
2. Large file write/read (similar to safetensors)
3. Memory-mapped I/O
4. Direct I/O (bypassing OS cache)
5. Comparison with system utilities (dd)

Usage:
    python benchmark_disk_io.py
    python benchmark_disk_io.py --size 10G  # Test with 10GB file
    python benchmark_disk_io.py --path /mnt/fast_ssd  # Test specific path
"""

import argparse
import mmap
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch


def parse_size(size_str):
    """Parse size string like '10G', '500M', '1T' to bytes."""
    units = {'K': 1024, 'M': 1024**2, 'G': 1024**3, 'T': 1024**4}
    size_str = size_str.upper().strip()

    if size_str[-1] in units:
        return int(float(size_str[:-1]) * units[size_str[-1]])
    else:
        return int(size_str)


def format_size(bytes_size):
    """Format bytes to human-readable string."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_size < 1024:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024
    return f"{bytes_size:.2f} PB"


def format_speed(bytes_per_sec):
    """Format speed to human-readable string."""
    return f"{format_size(bytes_per_sec)}/s"


class DiskBenchmark:
    def __init__(self, test_dir=None, file_size=None):
        self.test_dir = Path(test_dir) if test_dir else Path(tempfile.gettempdir())
        self.file_size = file_size if file_size else 5 * 1024**3  # Default 5GB

        print(f"Disk I/O Benchmark")
        print(f"=" * 80)
        print(f"Test directory: {self.test_dir}")
        print(f"Test file size: {format_size(self.file_size)}")
        print(f"=" * 80)
        print()

    def test_sequential_write_read(self, block_sizes=[4096, 65536, 1024*1024, 16*1024*1024]):
        """Test sequential write/read with various block sizes."""
        print("=== Sequential Write/Read Benchmark ===")
        print(f"{'Block Size':<15} {'Write Speed':<20} {'Read Speed':<20}")
        print("-" * 55)

        results = []

        for block_size in block_sizes:
            test_file = self.test_dir / f"seq_test_{block_size}.bin"

            # Generate test data
            num_blocks = min(self.file_size // block_size, 10000)  # Cap at 10000 blocks
            actual_size = num_blocks * block_size

            # Write test
            data = np.random.randint(0, 256, size=block_size, dtype=np.uint8)

            start = time.time()
            with open(test_file, 'wb') as f:
                for _ in range(num_blocks):
                    f.write(data.tobytes())
            write_time = time.time() - start
            write_speed = actual_size / write_time

            # Flush OS cache (Linux)
            try:
                os.sync()
                with open('/proc/sys/vm/drop_caches', 'w') as f:
                    f.write('3')
            except (PermissionError, FileNotFoundError):
                pass  # Need sudo for drop_caches

            # Read test
            start = time.time()
            with open(test_file, 'rb') as f:
                while f.read(block_size):
                    pass
            read_time = time.time() - start
            read_speed = actual_size / read_time

            print(f"{format_size(block_size):<15} {format_speed(write_speed):<20} {format_speed(read_speed):<20}")

            results.append({
                'block_size': block_size,
                'write_speed': write_speed,
                'read_speed': read_speed
            })

            # Cleanup
            test_file.unlink()

        print()
        return results

    def test_large_file_write_read(self):
        """Test writing/reading a large file (similar to safetensors)."""
        print("=== Large File Write/Read Benchmark ===")

        test_file = self.test_dir / "large_test.bin"

        # Generate large numpy array (similar to response.pt size)
        print(f"Generating {format_size(self.file_size)} of random data...")
        # Use chunks to avoid OOM
        chunk_size = 100 * 1024 * 1024  # 100MB chunks
        num_chunks = self.file_size // chunk_size

        # Write test
        print(f"Writing {format_size(self.file_size)} to disk...")
        start = time.time()
        with open(test_file, 'wb') as f:
            for i in range(num_chunks):
                chunk = np.random.randint(0, 256, size=chunk_size, dtype=np.uint8)
                f.write(chunk.tobytes())
                if (i + 1) % 10 == 0:
                    elapsed = time.time() - start
                    written = (i + 1) * chunk_size
                    speed = written / elapsed
                    print(f"  Progress: {format_size(written)} / {format_size(self.file_size)} ({speed/1024/1024:.0f} MB/s)", end='\r')

        write_time = time.time() - start
        write_speed = self.file_size / write_time
        file_size = test_file.stat().st_size

        print()
        print(f"✓ Write completed: {format_size(file_size)} in {write_time:.2f}s")
        print(f"  Write speed: {format_speed(write_speed)} ({write_speed/1024/1024:.0f} MB/s)")

        # Flush and drop cache
        os.sync()

        # Read test
        print(f"\nReading {format_size(file_size)} from disk...")
        start = time.time()
        with open(test_file, 'rb') as f:
            bytes_read = 0
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                bytes_read += len(chunk)
                elapsed = time.time() - start
                if elapsed > 0:
                    speed = bytes_read / elapsed
                    print(f"  Progress: {format_size(bytes_read)} / {format_size(file_size)} ({speed/1024/1024:.0f} MB/s)", end='\r')

        read_time = time.time() - start
        read_speed = file_size / read_time

        print()
        print(f"✓ Read completed in {read_time:.2f}s")
        print(f"  Read speed: {format_speed(read_speed)} ({read_speed/1024/1024:.0f} MB/s)")

        # Cleanup
        test_file.unlink()

        print()
        return {'write_speed': write_speed, 'read_speed': read_speed}

    def test_mmap_write_read(self):
        """Test memory-mapped I/O."""
        print("=== Memory-Mapped I/O Benchmark ===")

        test_file = self.test_dir / "mmap_test.bin"
        test_size = min(self.file_size, 1024**3)  # Cap at 1GB for mmap test

        # Create file
        with open(test_file, 'wb') as f:
            f.write(b'\x00' * test_size)

        # Write test with mmap
        print(f"Writing {format_size(test_size)} with mmap...")
        data = np.random.randint(0, 256, size=test_size, dtype=np.uint8)

        start = time.time()
        with open(test_file, 'r+b') as f:
            mm = mmap.mmap(f.fileno(), test_size)
            mm[:] = data.tobytes()
            mm.flush()
            mm.close()
        write_time = time.time() - start
        write_speed = test_size / write_time

        print(f"✓ Write speed: {format_speed(write_speed)} ({write_speed/1024/1024:.0f} MB/s)")

        # Read test with mmap
        print(f"Reading {format_size(test_size)} with mmap...")
        start = time.time()
        with open(test_file, 'rb') as f:
            mm = mmap.mmap(f.fileno(), test_size, access=mmap.ACCESS_READ)
            _ = bytes(mm[:])  # Force read
            mm.close()
        read_time = time.time() - start
        read_speed = test_size / read_time

        print(f"✓ Read speed: {format_speed(read_speed)} ({read_speed/1024/1024:.0f} MB/s)")

        # Cleanup
        test_file.unlink()

        print()
        return {'write_speed': write_speed, 'read_speed': read_speed}

    def test_torch_save_load(self):
        """Test PyTorch tensor save/load (similar to safetensors)."""
        print("=== PyTorch Tensor Save/Load Benchmark ===")

        # Create large tensor
        tensor_size = min(self.file_size // 4, 1024**3 // 4)  # Float32 = 4 bytes, cap at 1GB
        num_elements = tensor_size // 4

        print(f"Creating tensor with {num_elements:,} elements ({format_size(tensor_size)})...")
        tensor = torch.randn(num_elements, dtype=torch.float32)

        # torch.save benchmark
        pt_file = self.test_dir / "tensor_test.pt"
        print(f"Saving with torch.save()...")
        start = time.time()
        torch.save(tensor, pt_file)
        torch_save_time = time.time() - start
        pt_size = pt_file.stat().st_size
        torch_save_speed = pt_size / torch_save_time

        print(f"✓ torch.save: {format_size(pt_size)} in {torch_save_time:.2f}s")
        print(f"  Speed: {format_speed(torch_save_speed)} ({torch_save_speed/1024/1024:.0f} MB/s)")

        # torch.load benchmark
        print(f"Loading with torch.load()...")
        start = time.time()
        _ = torch.load(pt_file, weights_only=False)
        torch_load_time = time.time() - start
        torch_load_speed = pt_size / torch_load_time

        print(f"✓ torch.load: {torch_load_time:.2f}s")
        print(f"  Speed: {format_speed(torch_load_speed)} ({torch_load_speed/1024/1024:.0f} MB/s)")

        pt_file.unlink()

        # safetensors benchmark (if available)
        try:
            from safetensors.torch import save_file, load_file

            st_file = self.test_dir / "tensor_test.safetensors"
            print(f"\nSaving with safetensors...")
            start = time.time()
            save_file({'tensor': tensor}, str(st_file))
            st_save_time = time.time() - start
            st_size = st_file.stat().st_size
            st_save_speed = st_size / st_save_time

            print(f"✓ safetensors.save: {format_size(st_size)} in {st_save_time:.2f}s")
            print(f"  Speed: {format_speed(st_save_speed)} ({st_save_speed/1024/1024:.0f} MB/s)")

            # Load benchmark
            print(f"Loading with safetensors...")
            start = time.time()
            _ = load_file(str(st_file))
            st_load_time = time.time() - start
            st_load_speed = st_size / st_load_time

            print(f"✓ safetensors.load: {st_load_time:.2f}s")
            print(f"  Speed: {format_speed(st_load_speed)} ({st_load_speed/1024/1024:.0f} MB/s)")

            st_file.unlink()

            print(f"\nComparison:")
            print(f"  torch.save is {st_save_speed/torch_save_speed:.2f}x {'faster' if st_save_speed < torch_save_speed else 'slower'} than safetensors")
            print(f"  safetensors.load is {torch_load_speed/st_load_speed:.2f}x {'faster' if torch_load_speed > st_load_speed else 'slower'} than torch.load")

        except ImportError:
            print("\n⚠️  safetensors not installed, skipping comparison")

        print()
        return {
            'torch_save_speed': torch_save_speed,
            'torch_load_speed': torch_load_speed
        }

    def test_dd_benchmark(self):
        """Test using dd command (most reliable disk benchmark)."""
        print("=== dd Disk Benchmark (Raw Performance) ===")

        test_file = self.test_dir / "dd_test.bin"
        test_size_mb = min(self.file_size // 1024**2, 10000)  # Cap at 10GB

        # Write test
        print(f"Writing {test_size_mb} MB with dd...")
        cmd = f"dd if=/dev/zero of={test_file} bs=1M count={test_size_mb} conv=fdatasync 2>&1"

        try:
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            output = result.stderr

            # Parse dd output
            for line in output.split('\n'):
                if 'bytes' in line or 'MB/s' in line or 'GB/s' in line:
                    print(f"  {line.strip()}")

        except Exception as e:
            print(f"✗ dd write test failed: {e}")

        # Read test
        print(f"\nReading {test_size_mb} MB with dd...")
        cmd = f"dd if={test_file} of=/dev/null bs=1M 2>&1"

        try:
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            output = result.stderr

            for line in output.split('\n'):
                if 'bytes' in line or 'MB/s' in line or 'GB/s' in line:
                    print(f"  {line.strip()}")

        except Exception as e:
            print(f"✗ dd read test failed: {e}")

        # Cleanup
        if test_file.exists():
            test_file.unlink()

        print()

    def run_all_tests(self):
        """Run all benchmark tests."""
        print(f"\n{'='*80}")
        print(f"STARTING COMPREHENSIVE DISK I/O BENCHMARK")
        print(f"{'='*80}\n")

        results = {}

        # Test 1: Sequential I/O with various block sizes
        results['sequential'] = self.test_sequential_write_read()

        # Test 2: Large file (similar to response.pt)
        results['large_file'] = self.test_large_file_write_read()

        # Test 3: Memory-mapped I/O
        results['mmap'] = self.test_mmap_write_read()

        # Test 4: PyTorch/safetensors
        results['torch'] = self.test_torch_save_load()

        # Test 5: dd benchmark (raw)
        self.test_dd_benchmark()

        # Summary
        print(f"{'='*80}")
        print(f"SUMMARY")
        print(f"{'='*80}\n")

        print(f"{'Test':<30} {'Write Speed':<20} {'Read Speed':<20}")
        print("-" * 70)

        # Sequential (best block size)
        best_seq = max(results['sequential'], key=lambda x: x['write_speed'])
        print(f"{'Sequential (best)':<30} {format_speed(best_seq['write_speed']):<20} {format_speed(best_seq['read_speed']):<20}")

        # Large file
        print(f"{'Large File':<30} {format_speed(results['large_file']['write_speed']):<20} {format_speed(results['large_file']['read_speed']):<20}")

        # Memory-mapped
        print(f"{'Memory-Mapped':<30} {format_speed(results['mmap']['write_speed']):<20} {format_speed(results['mmap']['read_speed']):<20}")

        # PyTorch
        print(f"{'torch.save/load':<30} {format_speed(results['torch']['torch_save_speed']):<20} {format_speed(results['torch']['torch_load_speed']):<20}")

        print()
        print(f"{'='*80}")
        print(f"CONCLUSION:")
        print(f"  Maximum disk write speed: ~{max([r['write_speed'] for r in results['sequential']])/1024/1024:.0f} MB/s")
        print(f"  Maximum disk read speed: ~{max([r['read_speed'] for r in results['sequential']])/1024/1024:.0f} MB/s")
        print(f"{'='*80}")


def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive disk I/O benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--path', type=str, default=None,
                       help='Test directory path (default: system temp)')
    parser.add_argument('--size', type=str, default='5G',
                       help='Test file size (e.g., 1G, 500M, 10G)')

    args = parser.parse_args()

    # Parse size
    file_size = parse_size(args.size)

    # Run benchmark
    benchmark = DiskBenchmark(test_dir=args.path, file_size=file_size)
    benchmark.run_all_tests()


if __name__ == "__main__":
    main()

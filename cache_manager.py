"""
Advanced Cache Manager with Intelligent Memory Management
Provides multi-level caching with automatic eviction and compression.
"""

import pickle
import gzip
import hashlib
import json
import time
import os
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union, List, Tuple
from dataclasses import dataclass, asdict
from functools import wraps
import threading
from collections import OrderedDict

try:
    import psutil
    import joblib
    CACHE_DEPS_AVAILABLE = True
except ImportError:
    CACHE_DEPS_AVAILABLE = False

from utils import setup_logger


@dataclass
class CacheConfig:
    """Configuration for cache management."""
    max_memory_mb: int = 512
    max_disk_mb: int = 2048
    compression_threshold_kb: int = 100
    ttl_seconds: int = 3600
    enable_compression: bool = True
    cache_dir: str = "output/.cache"


class MemoryCache:
    """Thread-safe in-memory cache with LRU eviction."""
    
    def __init__(self, max_size_mb: int = 256):
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self.cache: OrderedDict = OrderedDict()
        self.cache_sizes: Dict[str, int] = {}
        self.current_size = 0
        self.lock = threading.RLock()
        
    def get(self, key: str) -> Optional[Any]:
        """Get item from cache."""
        with self.lock:
            if key in self.cache:
                # Move to end (most recently used)
                self.cache.move_to_end(key)
                return self.cache[key]
            return None
            
    def set(self, key: str, value: Any) -> bool:
        """Set item in cache with size tracking."""
        with self.lock:
            # Estimate size
            try:
                value_size = len(pickle.dumps(value))
            except:
                value_size = 1024  # Default size estimate
                
            # Remove existing key if present
            if key in self.cache:
                self.current_size -= self.cache_sizes[key]
                del self.cache[key]
                del self.cache_sizes[key]
                
            # Evict if necessary
            while (self.current_size + value_size > self.max_size_bytes and 
                   len(self.cache) > 0):
                oldest_key, _ = self.cache.popitem(last=False)
                self.current_size -= self.cache_sizes[oldest_key]
                del self.cache_sizes[oldest_key]
                
            # Add new item if it fits
            if value_size <= self.max_size_bytes:
                self.cache[key] = value
                self.cache_sizes[key] = value_size
                self.current_size += value_size
                return True
                
            return False
            
    def clear(self) -> None:
        """Clear all cache items."""
        with self.lock:
            self.cache.clear()
            self.cache_sizes.clear()
            self.current_size = 0
            
    def stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self.lock:
            return {
                'items': len(self.cache),
                'size_mb': self.current_size / (1024 * 1024),
                'max_size_mb': self.max_size_bytes / (1024 * 1024),
                'utilization': self.current_size / self.max_size_bytes if self.max_size_bytes > 0 else 0
            }


class DiskCache:
    """Persistent disk cache with compression and TTL."""
    
    def __init__(self, cache_dir: str, max_size_mb: int = 1024, enable_compression: bool = True):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self.enable_compression = enable_compression
        self.metadata_file = self.cache_dir / "metadata.json"
        self.lock = threading.RLock()
        
        # Load metadata
        self.metadata = self._load_metadata()
        
    def _load_metadata(self) -> Dict[str, Dict[str, Any]]:
        """Load cache metadata from disk."""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r') as f:
                    return json.load(f)
            except:
                pass
        return {}
        
    def _save_metadata(self) -> None:
        """Save cache metadata to disk."""
        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(self.metadata, f, indent=2)
        except Exception as e:
            logging.warning(f"Failed to save cache metadata: {e}")
            
    def _get_cache_path(self, key: str) -> Path:
        """Get cache file path for key."""
        key_hash = hashlib.md5(key.encode()).hexdigest()
        return self.cache_dir / f"{key_hash}.cache"
        
    def get(self, key: str) -> Optional[Any]:
        """Get item from disk cache."""
        with self.lock:
            if key not in self.metadata:
                return None
                
            metadata = self.metadata[key]
            
            # Check TTL
            if metadata.get('ttl') and time.time() > metadata['ttl']:
                self.delete(key)
                return None
                
            cache_path = self._get_cache_path(key)
            if not cache_path.exists():
                # Cleanup stale metadata
                del self.metadata[key]
                self._save_metadata()
                return None
                
            try:
                if metadata.get('compressed', False):
                    with gzip.open(cache_path, 'rb') as f:
                        return pickle.load(f)
                else:
                    with open(cache_path, 'rb') as f:
                        return pickle.load(f)
            except Exception as e:
                logging.warning(f"Failed to load cache item {key}: {e}")
                self.delete(key)
                return None
                
    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> bool:
        """Set item in disk cache."""
        with self.lock:
            try:
                cache_path = self._get_cache_path(key)
                
                # Serialize data
                data = pickle.dumps(value)
                compressed = False
                
                # Compress if beneficial and enabled
                if self.enable_compression and len(data) > 1024:  # 1KB threshold
                    compressed_data = gzip.compress(data)
                    if len(compressed_data) < len(data) * 0.9:  # 10% compression benefit
                        data = compressed_data
                        compressed = True
                        
                # Check if we need to evict items
                self._evict_if_needed(len(data))
                
                                                  # Save to disk
                 if compressed:
                     with open(cache_path, 'wb') as f:
                         f.write(data)
                 else:
                     with open(cache_path, 'wb') as f:
                         f.write(data)
                        
                # Update metadata
                self.metadata[key] = {
                    'size': len(data),
                    'compressed': compressed,
                    'created': time.time(),
                    'ttl': time.time() + ttl_seconds if ttl_seconds else None
                }
                self._save_metadata()
                return True
                
            except Exception as e:
                logging.warning(f"Failed to cache item {key}: {e}")
                return False
                
    def delete(self, key: str) -> bool:
        """Delete item from cache."""
        with self.lock:
            if key in self.metadata:
                cache_path = self._get_cache_path(key)
                try:
                    if cache_path.exists():
                        cache_path.unlink()
                    del self.metadata[key]
                    self._save_metadata()
                    return True
                except Exception as e:
                    logging.warning(f"Failed to delete cache item {key}: {e}")
            return False
            
    def _evict_if_needed(self, new_item_size: int) -> None:
        """Evict old items if cache is too large."""
        current_size = sum(meta['size'] for meta in self.metadata.values())
        
        while current_size + new_item_size > self.max_size_bytes and self.metadata:
            # Find oldest item
            oldest_key = min(self.metadata.keys(), 
                           key=lambda k: self.metadata[k]['created'])
            current_size -= self.metadata[oldest_key]['size']
            self.delete(oldest_key)
            
    def cleanup_expired(self) -> int:
        """Clean up expired cache items."""
        with self.lock:
            expired_keys = []
            current_time = time.time()
            
            for key, metadata in self.metadata.items():
                if metadata.get('ttl') and current_time > metadata['ttl']:
                    expired_keys.append(key)
                    
            for key in expired_keys:
                self.delete(key)
                
            return len(expired_keys)
            
    def stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self.lock:
            total_size = sum(meta['size'] for meta in self.metadata.values())
            compressed_items = sum(1 for meta in self.metadata.values() 
                                 if meta.get('compressed', False))
            
            return {
                'items': len(self.metadata),
                'size_mb': total_size / (1024 * 1024),
                'max_size_mb': self.max_size_bytes / (1024 * 1024),
                'utilization': total_size / self.max_size_bytes if self.max_size_bytes > 0 else 0,
                'compressed_items': compressed_items,
                'compression_ratio': compressed_items / len(self.metadata) if self.metadata else 0
            }


class SmartCacheManager:
    """Multi-level cache manager with automatic optimization."""
    
    def __init__(self, config: CacheConfig):
        self.config = config
        self.logger = setup_logger(__name__, None, "cache_manager")
        
        # Initialize cache layers
        self.memory_cache = MemoryCache(config.max_memory_mb)
        self.disk_cache = DiskCache(
            config.cache_dir, 
            config.max_disk_mb, 
            config.enable_compression
        )
        
        # Statistics
        self.stats = {
            'hits': {'memory': 0, 'disk': 0},
            'misses': 0,
            'sets': 0
        }
        
    def get(self, key: str) -> Optional[Any]:
        """Get item from cache (memory first, then disk)."""
        # Try memory cache first
        value = self.memory_cache.get(key)
        if value is not None:
            self.stats['hits']['memory'] += 1
            return value
            
        # Try disk cache
        value = self.disk_cache.get(key)
        if value is not None:
            self.stats['hits']['disk'] += 1
            # Promote to memory cache
            self.memory_cache.set(key, value)
            return value
            
        self.stats['misses'] += 1
        return None
        
    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        """Set item in cache."""
        ttl = ttl_seconds or self.config.ttl_seconds
        
        # Set in memory cache
        self.memory_cache.set(key, value)
        
        # Set in disk cache for persistence
        self.disk_cache.set(key, value, ttl)
        
        self.stats['sets'] += 1
        
    def delete(self, key: str) -> None:
        """Delete item from all cache layers."""
        # Remove from memory (no delete method, but we can clear if needed)
        self.disk_cache.delete(key)
        
    def clear(self) -> None:
        """Clear all caches."""
        self.memory_cache.clear()
        # Note: We don't clear disk cache by default for persistence
        
    def cleanup_expired(self) -> Dict[str, int]:
        """Clean up expired items and return cleanup stats."""
        disk_cleaned = self.disk_cache.cleanup_expired()
        return {'disk_cleaned': disk_cleaned}
        
    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive cache statistics."""
        memory_stats = self.memory_cache.stats()
        disk_stats = self.disk_cache.stats()
        
        total_hits = self.stats['hits']['memory'] + self.stats['hits']['disk']
        total_requests = total_hits + self.stats['misses']
        hit_rate = total_hits / total_requests if total_requests > 0 else 0
        
        return {
            'hit_rate': hit_rate,
            'total_requests': total_requests,
            'memory': memory_stats,
            'disk': disk_stats,
            'stats': self.stats
        }


# Decorator for automatic caching
def cached(ttl_seconds: Optional[int] = None, key_func: Optional[Any] = None):
    """Decorator for automatic function caching."""
    def decorator(func):
        # Initialize cache manager if not exists
        if not hasattr(func, '_cache_manager'):
            cache_config = CacheConfig()
            func._cache_manager = SmartCacheManager(cache_config)
            
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Generate cache key
            if key_func:
                cache_key = key_func(*args, **kwargs)
            else:
                # Default key generation
                key_parts = [func.__name__]
                key_parts.extend([str(arg) for arg in args])
                key_parts.extend([f"{k}={v}" for k, v in sorted(kwargs.items())])
                cache_key = hashlib.md5("|".join(key_parts).encode()).hexdigest()
                
            # Try to get from cache
            result = func._cache_manager.get(cache_key)
            if result is not None:
                return result
                
            # Execute function and cache result
            result = func(*args, **kwargs)
            func._cache_manager.set(cache_key, result, ttl_seconds)
            
            return result
            
        # Add cache management methods to function
        wrapper.cache_stats = lambda: func._cache_manager.get_stats()
        wrapper.cache_clear = lambda: func._cache_manager.clear()
        wrapper.cache_cleanup = lambda: func._cache_manager.cleanup_expired()
        
        return wrapper
    return decorator


# Example usage
if __name__ == "__main__":
    # Initialize cache manager
    config = CacheConfig(max_memory_mb=64, max_disk_mb=256)
    cache = SmartCacheManager(config)
    
    # Example caching
    cache.set("test_key", {"data": "example", "numbers": [1, 2, 3]})
    result = cache.get("test_key")
    print(f"Cached result: {result}")
    
    # Example with decorator
    @cached(ttl_seconds=300)
    def expensive_computation(n: int) -> int:
        """Simulate expensive computation."""
        time.sleep(1)  # Simulate work
        return n ** 2
        
    # First call - will compute and cache
    start = time.time()
    result1 = expensive_computation(100)
    print(f"First call took {time.time() - start:.2f}s, result: {result1}")
    
    # Second call - will use cache
    start = time.time()
    result2 = expensive_computation(100)
    print(f"Second call took {time.time() - start:.2f}s, result: {result2}")
    
    print(f"Cache stats: {expensive_computation.cache_stats()}") 
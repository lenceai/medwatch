#!/usr/bin/env python3
"""Resource monitoring script for MediWatch Pipeline v5.2.0"""

import psutil
import time
import json
from datetime import datetime
from pathlib import Path

def monitor_resources(duration=60, interval=5):
    """Monitor system resources and save to file."""
    monitoring_data = []
    
    for _ in range(duration // interval):
        timestamp = datetime.now().isoformat()
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage('.')
        
        data_point = {
            'timestamp': timestamp,
            'cpu_percent': cpu_percent,
            'memory_percent': memory.percent,
            'memory_available_gb': memory.available / (1024**3),
            'disk_free_gb': disk.free / (1024**3)
        }
        
        monitoring_data.append(data_point)
        print(f"CPU: {cpu_percent:.1f}%, Memory: {memory.percent:.1f}%, Disk: {disk.free/(1024**3):.1f}GB")
        
        time.sleep(interval)
    
    # Save monitoring data
    output_file = Path("output/logs/resource_monitoring.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(monitoring_data, f, indent=2)
    
    print(f"Monitoring data saved to: {output_file}")

if __name__ == "__main__":
    monitor_resources()

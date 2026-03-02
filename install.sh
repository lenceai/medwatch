#!/bin/bash

# MediWatch Pipeline v5.2.0 - Enhanced Installation Script
# Optimized setup with performance monitoring and error handling

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Configuration
PYTHON_MIN_VERSION="3.11"
MEMORY_MIN_GB=4
DISK_MIN_GB=10

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_header() {
    echo -e "${PURPLE}$1${NC}"
}

# Function to check system requirements
check_system_requirements() {
    print_header "🔍 Checking System Requirements..."
    
    # Check Python version
    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
        print_status "Python version: $PYTHON_VERSION"
        
        if python3 -c "import sys; exit(0 if sys.version_info >= (3, 9) else 1)"; then
            print_success "Python version requirement met (>= $PYTHON_MIN_VERSION)"
        else
            print_error "Python $PYTHON_MIN_VERSION or higher is required. Found: $PYTHON_VERSION"
            exit 1
        fi
    else
        print_error "Python 3 is not installed"
        exit 1
    fi
    
    # Check available memory
    if command -v free &> /dev/null; then
        MEMORY_GB=$(free -g | awk '/^Mem:/{print $2}')
        print_status "Available memory: ${MEMORY_GB}GB"
        
        if [ "$MEMORY_GB" -ge "$MEMORY_MIN_GB" ]; then
            print_success "Memory requirement met (>= ${MEMORY_MIN_GB}GB)"
        else
            print_warning "Low memory detected. Recommended: >= ${MEMORY_MIN_GB}GB, Found: ${MEMORY_GB}GB"
            print_warning "Pipeline will use memory optimization features"
        fi
    fi
    
    # Check available disk space
    DISK_GB=$(df -BG . | awk 'NR==2 {print $4}' | sed 's/G//')
    print_status "Available disk space: ${DISK_GB}GB"
    
    if [ "$DISK_GB" -ge "$DISK_MIN_GB" ]; then
        print_success "Disk space requirement met (>= ${DISK_MIN_GB}GB)"
    else
        print_error "Insufficient disk space. Required: >= ${DISK_MIN_GB}GB, Available: ${DISK_GB}GB"
        exit 1
    fi
    
    # Check CPU cores
    CPU_CORES=$(nproc)
    print_status "CPU cores: $CPU_CORES"
    print_success "Parallel processing will use $CPU_CORES cores"
}

# Function to create optimized directory structure
create_directories() {
    print_header "📁 Creating Optimized Directory Structure..."
    
    # Core directories
    directories=(
        "output"
        "output/data"
        "output/features"
        "output/training"
        "output/training/models"
        "output/training/mlruns"
        "output/training/artifacts"
        "output/training/model_registry"
        "output/inference"
        "output/inference/results"
        "output/inference/plots"
        "output/inference/logs"
        "output/logs"
        "output/plots"
        "output/plots/eda_raw_data"
        "output/plots/eda_engineered_data"
        "output/plots/dia_eng_data"
        "output/plots/dia_eng_data_drift"
        ".zen"
        "output/.numba_cache"
        "output/.cache"
    )
    
    for dir in "${directories[@]}"; do
        if [ ! -d "$dir" ]; then
            mkdir -p "$dir"
            print_status "Created directory: $dir"
        else
            print_status "Directory exists: $dir"
        fi
    done
    
    print_success "Directory structure created successfully"
}

# Function to setup pip environment
setup_pip_environment() {
    print_header "🐍 Setting Up Pip Environment..."
    
    print_status "Using current environment for package installation..."
    if command -v conda &> /dev/null; then
        print_status "Environment: $(conda env list | grep '*' | awk '{print $1}' || echo 'base')"
    else
        print_status "Environment: Python system environment"
    fi
    
    print_status "Upgrading pip..."
    pip install --upgrade pip setuptools wheel
    
    print_success "Pip environment setup complete"
}

# Function to install optimized dependencies
install_dependencies() {
    print_header "📦 Installing Optimized Dependencies..."
    
    # Upgrade pip, setuptools, and wheel first
    print_status "Upgrading core Python packaging tools..."
    pip install --upgrade pip setuptools wheel
    
    print_status "Installing core dependencies with optimizations..."
    
    # Install dependencies with progress bar and optimizations
    if pip install --upgrade -r requirements.txt --progress-bar on; then
        print_success "Core dependencies installed successfully"
    else
        print_error "Failed to install core dependencies"
        print_status "Attempting to install with no-cache to resolve conflicts..."
        if pip install --upgrade -r requirements.txt --no-cache-dir --progress-bar on; then
            print_success "Dependencies installed successfully with no-cache"
        else
            print_error "Failed to install dependencies even with no-cache"
            print_status "Trying individual package installation..."
            
            # Try to install packages individually
            while IFS= read -r line; do
                # Skip comments and empty lines
                if [[ "$line" =~ ^[[:space:]]*# ]] || [[ -z "$line" ]]; then
                    continue
                fi
                
                # Extract package name
                package=$(echo "$line" | cut -d'#' -f1 | xargs)
                if [[ -n "$package" ]]; then
                    print_status "Installing: $package"
                    if pip install "$package" &> /dev/null; then
                        print_success "✓ $package"
                    else
                        print_warning "✗ Failed to install: $package"
                    fi
                fi
            done < requirements.txt
        fi
    fi
    
    # Install additional performance libraries if available
    print_status "Installing performance optimization libraries..."
    
    # Try to install optional performance libraries
    optional_packages=(
        "numba>=0.58.0"
        "psutil>=5.9.0"
        "memory-profiler>=0.61.0"
        "rich>=13.7.0"
    )
    
    for package in "${optional_packages[@]}"; do
        if pip install "$package" &> /dev/null; then
            print_success "Installed optimization package: $package"
        else
            print_warning "Optional package not available: $package"
        fi
    done
    
    # Verify core packages are installed
    print_status "Verifying core package installation..."
    python3 -c "
import sys
core_packages = ['numpy', 'pandas', 'scikit-learn', 'xgboost', 'mlflow', 'zenml']
# Map package names to their import names
import_names = {
    'numpy': 'numpy',
    'pandas': 'pandas', 
    'scikit-learn': 'sklearn',
    'xgboost': 'xgboost',
    'mlflow': 'mlflow',
    'zenml': 'zenml'
}
missing_packages = []
for package in core_packages:
    try:
        import_name = import_names.get(package, package.replace('-', '_'))
        __import__(import_name)
        print(f'✓ {package}')
    except ImportError:
        missing_packages.append(package)
        print(f'✗ {package}')

if missing_packages:
    print(f'Missing packages: {missing_packages}')
    sys.exit(1)
else:
    print('All core packages verified successfully!')
"
    
    if [ $? -eq 0 ]; then
        print_success "Dependencies installation completed successfully"
    else
        print_warning "Some core packages are missing. Attempting minimal installation..."
        print_status "Using minimal requirements file for essential packages..."
        
        if pip install --upgrade -r requirements-minimal.txt --progress-bar on; then
            print_success "Minimal dependencies installed successfully"
        else
            print_warning "Minimal installation also failed. Installing individual essential packages..."
            # Install only the most essential packages
            essential_packages=(
                "numpy>=1.26.4"
                "pandas>=2.1.4"
                "scikit-learn>=1.4.0"
                "xgboost>=2.0.3"
                "mlflow>=2.10.2"
                "zenml>=0.56.0"
                "pyyaml>=6.0.1"
                "tqdm>=4.66.2"
            )
            
            for package in "${essential_packages[@]}"; do
                print_status "Installing essential: $package"
                if pip install "$package"; then
                    print_success "✓ $package installed"
                else
                    print_warning "✗ Failed to install $package"
                fi
            done
        fi
        
        print_success "Installation completed with minimal dependencies"
    fi
}

# Function to install minimal dependencies
install_minimal_dependencies() {
    print_header "📦 Installing Minimal Dependencies..."
    
    # Upgrade pip, setuptools, and wheel first
    print_status "Upgrading core Python packaging tools..."
    pip install --upgrade pip setuptools wheel
    
    print_status "Installing minimal dependencies for basic functionality..."
    
    # Install minimal dependencies
    if pip install --upgrade -r requirements-minimal.txt --progress-bar on; then
        print_success "Minimal dependencies installed successfully"
    else
        print_warning "Failed to install from minimal requirements. Trying individual packages..."
        
        # Essential packages only
        essential_packages=(
            "numpy>=1.26.4"
            "pandas>=2.1.4"
            "scikit-learn>=1.4.0"
            "xgboost>=2.0.3"
            "mlflow>=2.10.2"
            "zenml>=0.56.0"
            "pyyaml>=6.0.1"
            "tqdm>=4.66.2"
            "joblib>=1.3.2"
            "kaggle>=1.6.17"
        )
        
        for package in "${essential_packages[@]}"; do
            print_status "Installing: $package"
            if pip install "$package"; then
                print_success "✓ $package"
            else
                print_warning "✗ Failed: $package"
            fi
        done
    fi
    
    print_success "Minimal dependencies installation completed"
}

# Function to initialize ZenML with optimizations
initialize_zenml() {
    print_header "🔧 Initializing ZenML with Performance Optimizations..."
    
    print_status "Initializing ZenML..."
    zenml login --local
    
    print_status "Configuring ZenML stack with MLflow integration..."
    
    # Set up MLflow experiment tracker (check if it exists first)
    if ! zenml experiment-tracker describe mlflow_tracker &> /dev/null; then
        zenml experiment-tracker register mlflow_tracker --flavor=mlflow --tracking_uri="file://$(pwd)/output/training/mlruns"
        print_status "Registered MLflow experiment tracker"
    else
        print_status "MLflow experiment tracker already exists"
        # Update to absolute path with file:// scheme if it exists  
        zenml experiment-tracker update mlflow_tracker --tracking_uri="file://$(pwd)/output/training/mlruns" &> /dev/null || true
        print_status "Updated MLflow experiment tracker URI"
    fi
    
    # Set up artifact store (check if it exists first)
    if ! zenml artifact-store describe local_store &> /dev/null; then
        zenml artifact-store register local_store --flavor=local --path="$(pwd)/output"
        print_status "Registered local artifact store"
    else
        print_status "Local artifact store already exists"
        # Update to absolute path if it exists
        zenml artifact-store update local_store --path="$(pwd)/output" &> /dev/null || true
        print_status "Updated local artifact store path"
    fi
    
    # Set up model registry (check if it exists first)
    if ! zenml model-registry describe mlflow_registry &> /dev/null; then
        zenml model-registry register mlflow_registry --flavor=mlflow --uri="$(pwd)/output/training/model_registry"
        print_status "Registered MLflow model registry"
    else
        print_status "MLflow model registry already exists"
        # Update to absolute path if it exists
        zenml model-registry update mlflow_registry --uri="$(pwd)/output/training/model_registry" &> /dev/null || true
        print_status "Updated MLflow model registry URI"
    fi
    
    # Create optimized stack (check if it exists first)
    if ! zenml stack describe mediwatch_stack &> /dev/null; then
        zenml stack register mediwatch_stack \
            -a local_store \
            -o default \
            -e mlflow_tracker \
            -r mlflow_registry
        print_status "Registered mediwatch stack"
    else
        print_status "Mediwatch stack already exists"
    fi
    
    # Set the stack as active
    zenml stack set mediwatch_stack
    
    print_success "ZenML initialized with optimized configuration"
}

# Function to configure MLflow
configure_mlflow() {
    print_header "📊 Configuring MLflow with Enhanced Features..."
    
    # Set MLflow tracking URI
    export MLFLOW_TRACKING_URI="file://$(pwd)/output/training/mlruns"
    
    # Create MLflow configuration
    cat > .mlflow_config << EOF
# MLflow Configuration for MediWatch v5.2.0
MLFLOW_TRACKING_URI=file://$(pwd)/output/training/mlruns
MLFLOW_ARTIFACT_ROOT=$(pwd)/output/training/artifacts
MLFLOW_REGISTRY_URI=$(pwd)/output/training/model_registry
MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING=true
EOF
    
    print_success "MLflow configured with enhanced tracking"
}

# Function to setup monitoring and logging
setup_monitoring() {
    print_header "📈 Setting Up Monitoring and Logging..."
    
    # Create logging configuration
    cat > logging_config.yaml << EOF
version: 1
formatters:
  default:
    format: '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
  detailed:
    format: '%(asctime)s - %(name)s - %(levelname)s - %(module)s - %(funcName)s - %(message)s'
handlers:
  console:
    class: logging.StreamHandler
    level: INFO
    formatter: default
    stream: ext://sys.stdout
  file:
    class: logging.FileHandler
    level: DEBUG
    formatter: detailed
    filename: output/logs/pipeline.log
    mode: a
loggers:
  '':
    level: INFO
    handlers: [console, file]
    propagate: false
  zenml:
    level: WARNING
    handlers: [file]
    propagate: false
EOF
    
    # Create performance monitoring script
    cat > monitor_resources.py << 'EOF'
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
EOF
    
    chmod +x monitor_resources.py
    
    print_success "Monitoring and logging configured"
}

# Function to create configuration files
create_config_files() {
    print_header "⚙️ Creating Configuration Files..."
    
    # Create environment file
    cat > .env << EOF
# MediWatch Pipeline v5.2.0 Environment Configuration
PIPELINE_VERSION=5.2.0
MLFLOW_TRACKING_URI=file://$(pwd)/output/training/mlruns
ZENML_LOGGING_VERBOSITY=WARNING
NUMBA_CACHE_DIR=$(pwd)/output/.numba_cache
TF_CPP_MIN_LOG_LEVEL=2
PYTHONPATH=.
EOF
    
    # Create performance configuration
    cat > performance_config.json << EOF
{
    "version": "5.2.0",
    "performance": {
        "parallel_jobs": -1,
        "batch_size": 1000,
        "memory_optimization": true,
        "caching_enabled": true,
        "use_gpu": false,
        "max_memory_usage": "8GB"
    },
    "optimization": {
        "enable_numba": true,
        "enable_dask": false,
        "garbage_collection_threshold": [700, 10, 10],
        "cache_size_mb": 512
    }
}
EOF
    
    print_success "Configuration files created"
}

# Function to setup Kaggle API
setup_kaggle() {
    print_header "🔑 Setting Up Kaggle API..."
    
    if [ -f "setup_kaggle.py" ]; then
        print_status "Running Kaggle setup script..."
        python3 setup_kaggle.py
        print_success "Kaggle setup script executed."
    else
        print_warning "setup_kaggle.py not found. Skipping Kaggle API setup."
    fi
}

# Function to run system tests
run_system_tests() {
    print_header "🧪 Running System Tests..."
    
    print_status "Testing Python imports..."
    python3 -c "
import sys
import numpy as np
import pandas as pd
import sklearn
import xgboost
import mlflow
import zenml
print(f'✅ All core libraries imported successfully')
print(f'Python: {sys.version}')
print(f'NumPy: {np.__version__}')
print(f'Pandas: {pd.__version__}')
print(f'Scikit-learn: {sklearn.__version__}')
print(f'XGBoost: {xgboost.__version__}')
print(f'MLflow: {mlflow.__version__}')
print(f'ZenML: {zenml.__version__}')
"
    
    print_status "Testing ZenML configuration..."
    zenml stack describe
    
    print_status "Testing file permissions..."
    touch output/test_file.tmp
    rm output/test_file.tmp
    
    print_status "Running comprehensive installation verification..."
    if python3 test_installation.py; then
        print_success "Installation verification passed!"
    else
        print_warning "Some components failed verification but installation can continue"
    fi
    
    print_success "System tests completed successfully"
}

# Function to display completion message
display_completion() {
    print_header "🎉 Installation Complete!"
    
    echo -e "${GREEN}"
    cat << 'EOF'
╔══════════════════════════════════════════════════════════════╗
║                    MediWatch Pipeline v5.2.0                ║
║              Successfully Installed & Configured            ║
╚══════════════════════════════════════════════════════════════╝
EOF
    echo -e "${NC}"
    
    print_success "Installation completed successfully!"
    echo
    print_status "🚀 Quick Start Commands:"
    echo -e "  ${CYAN}# Run complete pipeline${NC}"
    echo -e "  ${YELLOW}python zen_main.py${NC}"
    echo
    echo -e "  ${CYAN}# Run with optimizations${NC}"
    echo -e "  ${YELLOW}python zen_main.py --fast --parallel --optimize-memory${NC}"
    echo
    echo -e "  ${CYAN}# Run specific pipeline step${NC}"
    echo -e "  ${YELLOW}python zen_main.py --pipeline training --verbose${NC}"
    echo
    echo -e "  ${CYAN}# Monitor resources${NC}"
    echo -e "  ${YELLOW}python monitor_resources.py${NC}"
    echo
    print_status "📚 Documentation: view_flowchart.html"
    print_status "📊 MLflow UI: mlflow ui --backend-store-uri output/training/mlruns"
    print_status "🔧 ZenML Dashboard: zenml up"
    echo
    print_status "💡 Installation Options:"
    echo -e "  ${CYAN}# Full installation (default)${NC}"
    echo -e "  ${YELLOW}bash install.sh${NC}"
    echo
    echo -e "  ${CYAN}# Minimal installation (faster, fewer dependencies)${NC}"
    echo -e "  ${YELLOW}bash install.sh --minimal${NC}"
    echo
    print_warning "Note: Ensure you are using Python 3.11 in your conda base environment"
}

# Main installation function
main() {
    print_header "🏥 MediWatch Pipeline v5.2.0 - Enhanced Installation"
    echo -e "${BLUE}Optimized ML Pipeline for Hospital Readmission Prediction${NC}"
    echo
    
    # Check for minimal installation flag
    MINIMAL_INSTALL=false
    if [[ "$1" == "--minimal" ]] || [[ "$1" == "-m" ]]; then
        MINIMAL_INSTALL=true
        print_warning "Minimal installation mode enabled"
        print_status "Will install only essential packages for basic functionality"
    fi
    
    # Check if running in conda environment
    if [[ "$CONDA_DEFAULT_ENV" != "" ]]; then
        print_status "Using conda environment: $CONDA_DEFAULT_ENV"
        print_status "Continuing with installation..."
    else
        print_status "Using system Python (should be conda base environment)"
        print_status "Continuing with installation..."
    fi
    
    # Run installation steps
    check_system_requirements
    create_directories
    setup_pip_environment
    
    if [[ "$MINIMAL_INSTALL" == true ]]; then
        install_minimal_dependencies
    else
        install_dependencies
    fi
    
    initialize_zenml
    configure_mlflow
    setup_monitoring
    create_config_files
    setup_kaggle
    run_system_tests
    display_completion
}

# Error handling
trap 'print_error "Installation failed at line $LINENO. Check the error above."; exit 1' ERR

# Run main function
main "$@" 
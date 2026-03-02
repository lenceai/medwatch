# Multi-stage build for optimized production image
FROM continuumio/miniconda3:latest as builder

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CONDA_AUTO_UPDATE_CONDA=false

# Update conda and create environment with Python 3.11
RUN conda update -n base -c defaults conda && \
    conda create -n base python=3.11 -y && \
    conda clean -a -y

# Activate base environment
SHELL ["conda", "run", "-n", "base", "/bin/bash", "-c"]

# Copy requirements file
WORKDIR /app
COPY requirements.txt ./

# Install dependencies with pip in conda environment
RUN conda run -n base pip install --no-cache-dir -r requirements.txt

# Production stage
FROM continuumio/miniconda3:latest as production

# Set up conda environment
ENV CONDA_AUTO_UPDATE_CONDA=false
RUN conda update -n base -c defaults conda && \
    conda create -n base python=3.11 -y && \
    conda clean -a -y

# Create non-root user
RUN groupadd -r mediwatch && useradd -r -g mediwatch mediwatch

# Copy conda environment from builder stage
COPY --from=builder /opt/conda /opt/conda

# Ensure conda is in PATH and activate base environment
ENV PATH="/opt/conda/bin:$PATH"
SHELL ["conda", "run", "-n", "base", "/bin/bash", "-c"]

# Set working directory
WORKDIR /app

# Copy application code
COPY --chown=mediwatch:mediwatch . .

# Create necessary directories
RUN mkdir -p output/{data,logs,features,training,inference,.cache,.numba_cache} \
    && chown -R mediwatch:mediwatch output

# Switch to non-root user
USER mediwatch

# Set environment variables for optimization
ENV PYTHONPATH=/app \
    NUMBA_CACHE_DIR=/app/output/.numba_cache \
    NUMBA_NUM_THREADS=4 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    MKL_NUM_THREADS=4

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD python -c "import sys; sys.exit(0)"

# Default command
CMD ["conda", "run", "-n", "base", "python", "zen_main.py"]

# Development stage
FROM production as development

USER root

# Install development dependencies
RUN conda run -n base pip install pytest black flake8 mypy pre-commit jupyter

# Install pre-commit hooks
COPY .pre-commit-config.yaml .
RUN conda run -n base pre-commit install

USER mediwatch

# Expose Jupyter port
EXPOSE 8888

CMD ["conda", "run", "-n", "base", "jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"] 
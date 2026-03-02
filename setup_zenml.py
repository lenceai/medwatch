#!/usr/bin/env python3
"""
ZenML Setup Script for MediWatch Project
Configures ZenML for different environments (local, development, production)
"""

import os
import subprocess
import sys
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_command(command, check=True, capture_output=False):
    """Run a shell command and handle errors."""
    try:
        logger.info(f"Running: {command}")
        result = subprocess.run(
            command,
            shell=True,
            check=check,
            capture_output=capture_output,
            text=True
        )
        if capture_output:
            return result.stdout.strip()
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        logger.error(f"Command failed: {command}")
        logger.error(f"Error: {e}")
        return False


def check_zenml_status():
    """Check current ZenML status."""
    try:
        output = run_command("zenml status", capture_output=True)
        logger.info("Current ZenML status:")
        logger.info(output)
        return True
    except:
        logger.warning("Unable to get ZenML status")
        return False


def setup_local_mode():
    """Set up ZenML in local mode (no server required)."""
    logger.info("Setting up ZenML in local mode...")
    
    # Disconnect from any existing server
    run_command("zenml disconnect", check=False)
    
    # Initialize ZenML locally
    if not run_command("zenml init", check=False):
        logger.warning("ZenML init failed, trying to reset...")
        # Remove existing config and try again
        zenml_dir = Path.home() / ".zenml"
        if zenml_dir.exists():
            logger.info("Removing existing ZenML config...")
            run_command(f"rm -rf {zenml_dir}", check=False)
        
        # Try init again
        run_command("zenml init")
    
    # Set default stack
    run_command("zenml stack set default", check=False)
    
    logger.info("✅ ZenML configured for local mode")
    return True


def setup_server_mode(port=8237):
    """Set up ZenML server mode."""
    logger.info(f"Setting up ZenML server on port {port}...")
    
    # Start ZenML server
    run_command(f"zenml up --port {port}", check=False)
    
    # Wait a moment for server to start
    import time
    time.sleep(3)
    
    # Connect to the server
    run_command(f"zenml connect --url http://localhost:{port}", check=False)
    
    logger.info(f"✅ ZenML server started on port {port}")
    return True


def setup_docker_mode():
    """Set up ZenML with Docker Compose."""
    logger.info("Setting up ZenML with Docker Compose...")
    
    # Check if docker-compose.yml exists
    if not Path("docker-compose.yml").exists():
        logger.error("docker-compose.yml not found. Please ensure you're in the project root.")
        return False
    
    # Start Docker Compose services
    run_command("docker-compose up -d")
    
    # Wait for services to start
    import time
    logger.info("Waiting for services to start...")
    time.sleep(10)
    
    # Connect to ZenML (it will be available through docker)
    run_command("zenml connect --url http://localhost:8237", check=False)
    
    logger.info("✅ ZenML configured with Docker Compose")
    return True


def verify_setup():
    """Verify ZenML setup is working."""
    logger.info("Verifying ZenML setup...")
    
    # Check status
    if not check_zenml_status():
        return False
    
    # Try to list stacks
    if not run_command("zenml stack list", check=False):
        logger.warning("Unable to list stacks")
        return False
    
    logger.info("✅ ZenML setup verified")
    return True


def main():
    """Main setup function."""
    print("🔧 MediWatch ZenML Setup")
    print("=" * 40)
    
    # Get environment preference
    environment = os.getenv("ZENML_MODE", "local").lower()
    
    if len(sys.argv) > 1:
        environment = sys.argv[1].lower()
    
    print(f"Setting up ZenML for: {environment}")
    print("\nAvailable modes:")
    print("  local  - Local mode (no server, recommended for development)")
    print("  server - Local server mode")
    print("  docker - Docker Compose with full stack")
    
    if environment not in ["local", "server", "docker"]:
        print(f"\nInvalid mode: {environment}")
        print("Defaulting to local mode...")
        environment = "local"
    
    print(f"\n🚀 Setting up {environment} mode...\n")
    
    # Setup based on environment
    success = False
    
    if environment == "local":
        success = setup_local_mode()
    elif environment == "server":
        success = setup_server_mode()
    elif environment == "docker":
        success = setup_docker_mode()
    
    if success:
        success = verify_setup()
    
    if success:
        print("\n🎉 ZenML setup completed successfully!")
        print("\nYou can now run:")
        print("  python zen_main.py --fast --n-trials 5")
        print("\nTo check status anytime:")
        print("  zenml status")
        print("  zenml stack list")
    else:
        print("\n❌ ZenML setup failed!")
        print("\nTroubleshooting options:")
        print("1. Try: python setup_zenml.py local")
        print("2. Manual reset: rm -rf ~/.zenml && zenml init")
        print("3. Run without ZenML: python training_pipeline.py --fast")
        return 1
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code) 
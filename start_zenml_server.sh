#!/bin/bash
# Stop any running ZenML server
export ZENML_DISABLE_CLIENT_SERVER_MISMATCH_WARNING=True
zenml logout --local 2>/dev/null || true
pkill -f "zenml" 2>/dev/null || true
sleep 2

# Start ZenML server in the background
export ZENML_AUTO_OPEN_DASHBOARD=false
zenml login --local > zenml_server.log 2>&1 &

echo "ZenML server starting in the background. Check zenml_server.log for details."
echo "Server will be available at: http://172.22.129.13:8237"

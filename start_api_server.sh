#!/bin/bash

# TRELLIS.2 API Server Startup Script

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8002}"

echo -e "${BLUE}================================${NC}"
echo -e "${BLUE}TRELLIS.2 API Server${NC}"
echo -e "${BLUE}================================${NC}"
echo ""
echo "Configuration:"
echo "  Host: $HOST"
echo "  Port: $PORT"
echo ""
echo -e "${YELLOW}Starting server...${NC}"
echo ""
echo "Access points:"
echo -e "  ${GREEN}API Docs:${NC}    http://localhost:$PORT/docs"
echo -e "  ${GREEN}Health:${NC}      http://localhost:$PORT/health"
echo -e "  ${GREEN}Generate:${NC}    http://localhost:$PORT/generate"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Start the server
python api_server.py --host "$HOST" --port "$PORT"



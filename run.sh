#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# RAG Chatbot — One-command startup script
# File: run.sh
#
# Usage:
#   chmod +x run.sh      (first time only)
#   ./run.sh             (every time after)
#
# What it does:
#   1. Activates conda environment
#   2. Starts Ollama LLM server
#   3. Pulls Mistral model if not already downloaded
#   4. Starts FastAPI backend
#   5. Starts Streamlit frontend
#   6. Opens browser automatically
#   7. Shuts everything down cleanly on Ctrl+C
# ─────────────────────────────────────────────────────────────────────────────

# ── Config — edit these to match your setup ───────────────────────────────────
CONDA_ENV="base"              # your conda environment name
BACKEND_PORT=8000
FRONTEND_PORT=8501
OLLAMA_MODEL="mistral"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Colors ────────────────────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m' # No Color

# ── Helpers ───────────────────────────────────────────────────────────────────
log()     { echo -e "${CYAN}[$(date +%H:%M:%S)]${NC} $1"; }
success() { echo -e "${GREEN}[✓]${NC} $1"; }
warn()    { echo -e "${YELLOW}[!]${NC} $1"; }
error()   { echo -e "${RED}[✗]${NC} $1"; }
header()  { echo -e "\n${BOLD}${BLUE}$1${NC}\n"; }

# Store background process IDs for cleanup
PIDS=()

# ── Cleanup on Ctrl+C ─────────────────────────────────────────────────────────
cleanup() {
    echo ""
    header "Shutting down RAG Chatbot..."

    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null
            log "Stopped process $pid"
        fi
    done

    # Stop Ollama if we started it
    if [ "$OLLAMA_STARTED_BY_US" = true ]; then
        log "Stopping Ollama..."
        pkill -f "ollama serve" 2>/dev/null
    fi

    success "All services stopped. Goodbye!"
    exit 0
}

trap cleanup SIGINT SIGTERM

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

clear
echo -e "${BOLD}${BLUE}"
echo "  ██████╗  █████╗  ██████╗      ██████╗██╗  ██╗ █████╗ ████████╗"
echo "  ██╔══██╗██╔══██╗██╔════╝     ██╔════╝██║  ██║██╔══██╗╚══██╔══╝"
echo "  ██████╔╝███████║██║  ███╗    ██║     ███████║███████║   ██║   "
echo "  ██╔══██╗██╔══██║██║   ██║    ██║     ██╔══██║██╔══██║   ██║   "
echo "  ██║  ██║██║  ██║╚██████╔╝    ╚██████╗██║  ██║██║  ██║   ██║   "
echo "  ╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝      ╚═════╝╚═╝  ╚═╝╚═╝  ╚═╝   ╚═╝  "
echo -e "${NC}"
echo -e "  ${CYAN}Local RAG Chatbot — No API Keys Required${NC}"
echo -e "  ${CYAN}Built by Sankha Suvra Ghosh${NC}"
echo ""
echo "─────────────────────────────────────────────────────────────────"
echo ""

# ── Step 1: Check we're in the right directory ────────────────────────────────
header "Step 1/5 — Checking project structure"

cd "$PROJECT_DIR" || { error "Could not enter project directory: $PROJECT_DIR"; exit 1; }

if [ ! -d "backend" ] || [ ! -d "frontend" ]; then
    error "backend/ or frontend/ directory not found."
    error "Make sure you're running this from the rag-chatbot root folder."
    exit 1
fi
success "Project directory: $PROJECT_DIR"

# ── Step 2: Activate conda environment ───────────────────────────────────────
header "Step 2/5 — Activating conda environment"

# Source conda so it's available in this script
CONDA_BASE=$(conda info --base 2>/dev/null)
if [ -z "$CONDA_BASE" ]; then
    error "Conda not found. Make sure Anaconda/Miniconda is installed."
    exit 1
fi

source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

if [ $? -ne 0 ]; then
    error "Failed to activate conda env: '$CONDA_ENV'"
    warn "Edit CONDA_ENV at the top of run.sh to match your environment name."
    warn "Your available envs:"
    conda env list
    exit 1
fi
success "Conda env active: $CONDA_ENV"

# Verify key packages
python -c "import fastapi, streamlit, langchain, faiss" 2>/dev/null
if [ $? -ne 0 ]; then
    warn "Some packages missing. Installing from requirements.txt..."
    pip install -r requirements.txt --quiet
    success "Dependencies installed."
fi

# ── Step 3: Start Ollama ──────────────────────────────────────────────────────
header "Step 3/5 — Starting Ollama LLM server"

OLLAMA_STARTED_BY_US=false

if ! command -v ollama &>/dev/null; then
    warn "Ollama not found — skipping. App will use HuggingFace Flan-T5 fallback."
else
    # Check if Ollama is already running
    if curl -sf http://localhost:11434/api/tags &>/dev/null; then
        success "Ollama already running."
    else
        log "Starting Ollama server..."
        ollama serve &>/dev/null &
        PIDS+=($!)
        OLLAMA_STARTED_BY_US=true

        # Wait for Ollama to be ready
        log "Waiting for Ollama to be ready..."
        for i in {1..15}; do
            if curl -sf http://localhost:11434/api/tags &>/dev/null; then
                success "Ollama server ready."
                break
            fi
            if [ $i -eq 15 ]; then
                warn "Ollama took too long to start — continuing anyway."
            fi
            sleep 1
        done
    fi

    # Pull model if not already downloaded
    if ollama list | grep -q "$OLLAMA_MODEL"; then
        success "Model '$OLLAMA_MODEL' already downloaded."
    else
        log "Pulling '$OLLAMA_MODEL' model (this may take a few minutes)..."
        ollama pull "$OLLAMA_MODEL"
        if [ $? -eq 0 ]; then
            success "Model '$OLLAMA_MODEL' downloaded."
        else
            warn "Model pull failed — app will use HuggingFace fallback."
        fi
    fi
fi

# ── Step 4: Start FastAPI backend ─────────────────────────────────────────────
header "Step 4/5 — Starting FastAPI backend"

# Check if port is already in use
if lsof -i ":$BACKEND_PORT" &>/dev/null; then
    warn "Port $BACKEND_PORT already in use."
    warn "Kill the existing process with: kill \$(lsof -t -i:$BACKEND_PORT)"
    warn "Attempting to continue anyway..."
fi

log "Starting FastAPI on port $BACKEND_PORT..."
uvicorn backend.main:app \
    --host 0.0.0.0 \
    --port "$BACKEND_PORT" \
    --reload \
    --log-level info \
    > logs/backend.log 2>&1 &

BACKEND_PID=$!
PIDS+=($BACKEND_PID)

# Wait for backend to be ready
log "Waiting for backend to be ready..."
for i in {1..20}; do
    if curl -sf "http://localhost:$BACKEND_PORT/health" &>/dev/null; then
        success "Backend ready → http://localhost:$BACKEND_PORT"
        success "API docs    → http://localhost:$BACKEND_PORT/docs"
        break
    fi
    if ! kill -0 $BACKEND_PID 2>/dev/null; then
        error "Backend process died. Check logs/backend.log for errors."
        cat logs/backend.log | tail -20
        exit 1
    fi
    if [ $i -eq 20 ]; then
        warn "Backend health check timed out — it may still be loading."
    fi
    sleep 1
done

# ── Step 5: Start Streamlit frontend ──────────────────────────────────────────
header "Step 5/5 — Starting Streamlit frontend"

log "Starting Streamlit on port $FRONTEND_PORT..."
streamlit run frontend/app.py \
    --server.port "$FRONTEND_PORT" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false \
    > logs/frontend.log 2>&1 &

FRONTEND_PID=$!
PIDS+=($FRONTEND_PID)

sleep 3

if ! kill -0 $FRONTEND_PID 2>/dev/null; then
    error "Frontend process died. Check logs/frontend.log for errors."
    cat logs/frontend.log | tail -20
    exit 1
fi

success "Frontend ready → http://localhost:$FRONTEND_PORT"

# ── All services up ───────────────────────────────────────────────────────────
echo ""
echo "─────────────────────────────────────────────────────────────────"
echo -e "${BOLD}${GREEN}  ✓ RAG Chatbot is running!${NC}"
echo "─────────────────────────────────────────────────────────────────"
echo ""
echo -e "  ${CYAN}🌐 App (Streamlit)${NC}  →  http://localhost:$FRONTEND_PORT"
echo -e "  ${CYAN}⚡ API (FastAPI)${NC}    →  http://localhost:$BACKEND_PORT"
echo -e "  ${CYAN}📖 API Docs${NC}         →  http://localhost:$BACKEND_PORT/docs"
echo ""
echo -e "  ${CYAN}📄 Backend logs${NC}     →  logs/backend.log"
echo -e "  ${CYAN}📄 Frontend logs${NC}    →  logs/frontend.log"
echo ""
echo -e "  ${YELLOW}Press Ctrl+C to stop all services${NC}"
echo ""
echo "─────────────────────────────────────────────────────────────────"

# Auto-open browser (works on most systems)
sleep 2
if command -v xdg-open &>/dev/null; then
    xdg-open "http://localhost:$FRONTEND_PORT" &>/dev/null &   # Linux
elif command -v open &>/dev/null; then
    open "http://localhost:$FRONTEND_PORT" &>/dev/null &       # macOS
fi

# ── Keep script alive — tail logs until Ctrl+C ────────────────────────────────
echo ""
log "Tailing logs (Ctrl+C to stop everything)..."
echo ""
tail -f logs/backend.log logs/frontend.log 2>/dev/null &
TAIL_PID=$!
PIDS+=($TAIL_PID)

# Wait forever
wait
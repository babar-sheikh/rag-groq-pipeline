# =============================================================================
# RAG Pipeline — One-Click Setup & Run
# =============================================================================
# This script does everything in order:
#   1. Checks Python is installed
#   2. Creates a virtual environment
#   3. Installs all dependencies
#   4. Checks for .env (copies .env.example if missing)
#   5. Checks GROQ_API_KEY is set
#   6. Downloads sample documents
#   7. Runs the full demo (ingest + queries + chat)
#
# Usage (from project root in PowerShell):
#   .\setup_and_run.ps1
#
# Flags:
#   .\setup_and_run.ps1 -SkipInstall     # skip venv + pip install
#   .\setup_and_run.ps1 -SkipDownload    # skip document download
#   .\setup_and_run.ps1 -SkipIngest      # skip ingestion (use existing store)
#   .\setup_and_run.ps1 -NoChat          # run queries only, no interactive chat
# =============================================================================

param(
    [switch]$SkipInstall,
    [switch]$SkipDownload,
    [switch]$SkipIngest,
    [switch]$NoChat
)

# ── Styling helpers ──────────────────────────────────────────────────────────
function Write-Header  { param($msg) Write-Host "`n==== $msg ====" -ForegroundColor Cyan }
function Write-Success { param($msg) Write-Host "  [OK] $msg"     -ForegroundColor Green }
function Write-Warn    { param($msg) Write-Host "  [!!] $msg"     -ForegroundColor Yellow }
function Write-Fail    { param($msg) Write-Host "  [XX] $msg"     -ForegroundColor Red }
function Write-Info    { param($msg) Write-Host "  --> $msg"      -ForegroundColor White }

# ── Banner ───────────────────────────────────────────────────────────────────
Clear-Host
Write-Host ""
Write-Host "  ██████╗  █████╗  ██████╗     ██████╗ ██╗██████╗ ███████╗██╗     ██╗███╗  ██╗███████╗" -ForegroundColor Cyan
Write-Host "  ██╔══██╗██╔══██╗██╔════╝     ██╔══██╗██║██╔══██╗██╔════╝██║     ██║████╗ ██║██╔════╝" -ForegroundColor Cyan
Write-Host "  ██████╔╝███████║██║  ███╗    ██████╔╝██║██████╔╝█████╗  ██║     ██║██╔██╗██║█████╗  " -ForegroundColor Cyan
Write-Host "  ██╔══██╗██╔══██║██║   ██║    ██╔═══╝ ██║██╔═══╝ ██╔══╝  ██║     ██║██║╚████║██╔══╝  " -ForegroundColor Cyan
Write-Host "  ██║  ██║██║  ██║╚██████╔╝    ██║     ██║██║     ███████╗███████╗██║██║ ╚███║███████╗" -ForegroundColor Cyan
Write-Host "  ╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝     ╚═╝     ╚═╝╚═╝     ╚══════╝╚══════╝╚═╝╚═╝  ╚══╝╚══════╝" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Powered by Groq LLM  |  ChromaDB  |  LangChain  |  sentence-transformers" -ForegroundColor DarkCyan
Write-Host ""

# ── Step 1: Python check ─────────────────────────────────────────────────────
Write-Header "Step 1/7  Checking Python"

try {
    $pyVersion = python --version 2>&1
    Write-Success "Found: $pyVersion"
} catch {
    Write-Fail "Python not found. Install from https://python.org and re-run."
    exit 1
}

# ── Step 2: Virtual environment ───────────────────────────────────────────────
if (-not $SkipInstall) {
    Write-Header "Step 2/7  Setting Up Virtual Environment"

    if (-not (Test-Path ".venv")) {
        Write-Info "Creating .venv ..."
        python -m venv .venv
        Write-Success "Virtual environment created."
    } else {
        Write-Success ".venv already exists — skipping creation."
    }

    # Activate
    Write-Info "Activating .venv ..."
    & ".venv\Scripts\Activate.ps1"
    Write-Success "Virtual environment activated."

    # ── Step 3: Install dependencies ─────────────────────────────────────────
    Write-Header "Step 3/7  Installing Dependencies"
    Write-Info "Running pip install -r requirements.txt ..."
    pip install -r requirements.txt --quiet
    if ($LASTEXITCODE -ne 0) {
        Write-Fail "pip install failed. Check requirements.txt and your internet connection."
        exit 1
    }
    Write-Success "All dependencies installed."
} else {
    Write-Warn "Skipping install (--SkipInstall). Activating .venv if it exists ..."
    if (Test-Path ".venv\Scripts\Activate.ps1") {
        & ".venv\Scripts\Activate.ps1"
        Write-Success "Virtual environment activated."
    } else {
        Write-Warn "No .venv found — using system Python."
    }
}

# ── Step 4: .env check ────────────────────────────────────────────────────────
Write-Header "Step 4/7  Checking Environment Configuration"

if (-not (Test-Path ".env")) {
    if (Test-Path ".env.example") {
        Copy-Item ".env.example" ".env"
        Write-Warn ".env not found — copied from .env.example."
        Write-Warn "Please open .env and set your GROQ_API_KEY, then re-run this script."
        Write-Host ""
        Write-Host "  Open .env with Notepad:" -ForegroundColor Yellow
        Write-Host "    notepad .env" -ForegroundColor White
        Write-Host ""
        exit 0
    } else {
        Write-Fail ".env and .env.example both missing. Cannot continue."
        exit 1
    }
} else {
    Write-Success ".env found."
}

# ── Step 5: GROQ_API_KEY check ────────────────────────────────────────────────
Write-Header "Step 5/7  Validating Groq API Key"

$envContent = Get-Content ".env" | Where-Object { $_ -match "^GROQ_API_KEY=" }
if ($envContent) {
    $apiKey = ($envContent -split "=", 2)[1].Trim().Trim('"').Trim("'")
} else {
    $apiKey = ""
}

if ([string]::IsNullOrWhiteSpace($apiKey) -or $apiKey -eq "your_groq_api_key_here") {
    Write-Fail "GROQ_API_KEY is not set in .env"
    Write-Host ""
    Write-Host "  1. Open .env in a text editor:" -ForegroundColor Yellow
    Write-Host "       notepad .env" -ForegroundColor White
    Write-Host ""
    Write-Host "  2. Replace 'your_groq_api_key_here' with your real key." -ForegroundColor Yellow
    Write-Host "     Get a free key at: https://console.groq.com" -ForegroundColor White
    Write-Host ""
    Write-Host "  3. Re-run this script." -ForegroundColor Yellow
    Write-Host ""
    exit 0
} else {
    $masked = $apiKey.Substring(0, [Math]::Min(8, $apiKey.Length)) + "****"
    Write-Success "GROQ_API_KEY detected: $masked"
}

# ── Step 6: Download sample documents ────────────────────────────────────────
if (-not $SkipDownload) {
    Write-Header "Step 6/7  Downloading Sample Documents"
    python download_samples.py
    if ($LASTEXITCODE -ne 0) {
        Write-Warn "Some downloads may have failed — continuing with what was downloaded."
    }
} else {
    Write-Warn "Skipping download (--SkipDownload)."
}

# ── Step 7: Run demo ──────────────────────────────────────────────────────────
Write-Header "Step 7/7  Running the RAG Demo"
Write-Host ""
Write-Host "  This will:" -ForegroundColor White
Write-Host "    • Ingest all docs in the docs/ folder into ChromaDB" -ForegroundColor DarkCyan
Write-Host "    • Run 9 sample queries across different documents" -ForegroundColor DarkCyan
Write-Host "    • Drop into an interactive chat session" -ForegroundColor DarkCyan
Write-Host ""

# Build demo.py args
$demoArgs = @()
if ($SkipDownload) { $demoArgs += "--skip-download" }
if ($SkipIngest)   { $demoArgs += "--skip-ingest"   }
if ($NoChat)       { $demoArgs += "--no-chat"        }

python demo.py @demoArgs

if ($LASTEXITCODE -ne 0) {
    Write-Fail "Demo exited with an error. Check the output above."
    exit 1
}

# ── Done ──────────────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "================================================================" -ForegroundColor Green
Write-Host "  All done! Here are some useful commands to keep going:" -ForegroundColor Green
Write-Host "================================================================" -ForegroundColor Green
Write-Host ""
Write-Host "  Chat with your docs:" -ForegroundColor Cyan
Write-Host "    python main.py chat" -ForegroundColor White
Write-Host ""
Write-Host "  Add your own document:" -ForegroundColor Cyan
Write-Host "    python main.py ingest C:\path\to\your\file.pdf" -ForegroundColor White
Write-Host ""
Write-Host "  Switch Groq model:" -ForegroundColor Cyan
Write-Host "    python main.py chat --model mixtral-8x7b-32768" -ForegroundColor White
Write-Host ""
Write-Host "  List all Groq models:" -ForegroundColor Cyan
Write-Host "    python main.py models" -ForegroundColor White
Write-Host ""
Write-Host "  Show what's indexed:" -ForegroundColor Cyan
Write-Host "    python main.py stats" -ForegroundColor White
Write-Host ""

# Run these CMD's,
#   Set-ExecutionPolicy Bypass -Scope Process
#   .\setup.ps1

$ErrorActionPreference = "Stop"

$EnvFile = Join-Path $PSScriptRoot ".env"
$PlaceholderGeminiKey = "AQ.A*************5A"

function New-DefaultEnvFile {
    $defaultLines = @(
        "APP_NAME=MedMemory AI Engine"
        "API_V1_STR=/api/v1"
        ""
        "ENV=development"
        "PYTHONUNBUFFERED=1"
        ""
        "MEDMEMORY_JWT_SECRET=medmemory-secret"
        ""
        "LLM_PROVIDER=ollama"
        "MEDMEMORY_LLM_TIMEOUT=60.0"
        ""
        "OLLAMA_BASE_URL=http://ollama:11434"
        "GEMINI_API_KEY="
        ""
        "MEDMEMORY_OLLAMA_MODEL=qwen2.5:3b"
        "OLLAMA_EMBED_MODEL=mxbai-embed-large:latest"
        ""
        "DATABASE_URL=postgresql://postgres:local_secret@postgres:5432/medmemory"
        ""
        "MEDMEMORY_QDRANT_HOST=qdrant"
        "MEDMEMORY_QDRANT_PORT=6333"
        "MEDMEMORY_QDRANT_API_KEY="
        ""
        "SMTP_USERNAME="
        "SMTP_PASSWORD="
    )
    [System.IO.File]::WriteAllLines($EnvFile, $defaultLines, [System.Text.UTF8Encoding]::new($false))
}

function Get-EnvValue {
    param([string]$Key)
    if (-not (Test-Path $EnvFile)) {
        return ""
    }
    $pattern = "^\s*" + [regex]::Escape($Key) + "\s*=(.*)$"
    foreach ($line in Get-Content $EnvFile) {
        if ($line -match $pattern) {
            return $Matches[1].Trim()
        }
    }
    return ""
}

function Set-EnvValue {
    param(
        [string]$Key,
        [string]$Value
    )
    if (-not (Test-Path $EnvFile)) {
        New-DefaultEnvFile
    }
    $pattern = "^\s*" + [regex]::Escape($Key) + "\s*="
    $updated = $false
    $newLines = [System.Collections.Generic.List[string]]::new()

    foreach ($line in Get-Content $EnvFile) {
        if ($line -match $pattern) {
            if (-not $updated) {
                $newLines.Add("$Key=$Value")
                $updated = $true
            }
        }
        else {
            $newLines.Add($line)
        }
    }

    if (-not $updated) {
        $newLines.Add("$Key=$Value")
    }

    [System.IO.File]::WriteAllLines($EnvFile, $newLines, [System.Text.UTF8Encoding]::new($false))
}

Write-Host ""
Write-Host "===================================="
Write-Host "  MedMemory Local Setup"
Write-Host "===================================="
Write-Host ""

# ------------------------------------
# Docker Check
# ------------------------------------
docker ps 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Docker is not running or not responding."
    exit 1
}

# ------------------------------------
# LLM & Embedding Provider Selection
# ------------------------------------
Write-Host "Select LLM & Embedding Provider:"
Write-Host "  1) Ollama (Local - qwen2.5:3b + mxbai-embed-large)"
Write-Host "  2) Gemini (Cloud - Google Gemini API)"
Write-Host ""

$Provider = ""
while (-not $Provider) {
    $choice = (Read-Host "Enter choice [1 or 2]").Trim().ToLowerInvariant()
    switch ($choice) {
        { $_ -in @("1", "ollama") } { $Provider = "ollama" }
        { $_ -in @("2", "gemini") } { $Provider = "gemini" }
        default {
            Write-Host "Invalid choice. Please enter 1 (Ollama) or 2 (Gemini)."
        }
    }
}

Write-Host ""
Write-Host "Selected Provider: $Provider"

if ($Provider -eq "gemini") {
    $existingKey = Get-EnvValue -Key "GEMINI_API_KEY"
    if ($existingKey -and ($existingKey -ne $PlaceholderGeminiKey)) {
        $inputKey = (Read-Host "GEMINI_API_KEY is already set in .env. Press Enter to keep it, or paste a new key").Trim()
        if ($inputKey) {
            $GeminiKey = $inputKey
        }
        else {
            $GeminiKey = $existingKey
        }
    }
    else {
        $GeminiKey = ""
        while (-not $GeminiKey) {
            $GeminiKey = (Read-Host "Enter your GEMINI_API_KEY").Trim()
            if (-not $GeminiKey) {
                Write-Host "GEMINI_API_KEY cannot be empty when using Gemini."
            }
        }
    }
    Set-EnvValue -Key "LLM_PROVIDER" -Value "gemini"
    Set-EnvValue -Key "GEMINI_API_KEY" -Value $GeminiKey
    Set-EnvValue -Key "COMPOSE_PROFILES" -Value ""
}
else {
    Set-EnvValue -Key "LLM_PROVIDER" -Value "ollama"
    Set-EnvValue -Key "COMPOSE_PROFILES" -Value "ollama"
}

Write-Host "Updated .env with LLM_PROVIDER=$Provider"
Write-Host ""

if ($Provider -eq "ollama") {
    Write-Host "[1/7] Starting containers (including Ollama)..."
    docker compose --profile ollama up -d --build

    Write-Host ""
    Write-Host "[2/7] Waiting for Ollama healthcheck..."
    while ($true) {
        try {
            $status = docker inspect `
                -f "{{.State.Health.Status}}" `
                medmemory-ollama 2>$null

            if ($status -eq "healthy") {
                break
            }
        }
        catch {}
        Write-Host "Waiting for Ollama..."
        Start-Sleep -Seconds 5
    }
    Write-Host "Ollama is healthy."

    Write-Host "[3/7] Checking Chat Model..."
    $models = docker exec medmemory-ollama ollama list

    if ($models -notmatch "qwen2.5:3b") {
        Write-Host "Installing qwen2.5:3b..."
        docker exec medmemory-ollama ollama pull qwen2.5:3b
    }
    else {
        Write-Host "qwen2.5:3b already installed."
    }

    Write-Host "[4/7] Checking Embedding Model..."
    $models = docker exec medmemory-ollama ollama list

    if ($models -notmatch "mxbai-embed-large") {
        Write-Host "Installing mxbai-embed-large..."
        docker exec medmemory-ollama ollama pull mxbai-embed-large
    }
    else {
        Write-Host "mxbai-embed-large already installed."
    }

    Write-Host ""
    Write-Host "[5/7] Waiting for FastAPI..."
    while ($true) {
        try {
            $status = docker inspect `
                -f "{{.State.Health.Status}}" `
                medmemory-backend 2>$null

            if ($status -eq "healthy") {
                break
            }
        }
        catch {}
        Write-Host "Waiting for FastAPI..."
        Start-Sleep -Seconds 5
    }
    Write-Host "FastAPI healthy."

    Write-Host ""
    Write-Host "[6/7] Running Prisma DB Push..."
    docker compose exec backend `
        prisma db push `
        --schema=app/prisma/schema.prisma

    Write-Host ""
    Write-Host "[7/7] Checking Services..."
    docker ps
}
else {
    Write-Host "[1/5] Starting containers (without Ollama)..."
    docker compose up -d --build

    Write-Host ""
    Write-Host "[2/5] Skipping Ollama image & model downloads (using Gemini for LLM & Embeddings)."

    Write-Host ""
    Write-Host "[3/5] Waiting for FastAPI..."
    while ($true) {
        try {
            $status = docker inspect `
                -f "{{.State.Health.Status}}" `
                medmemory-backend 2>$null

            if ($status -eq "healthy") {
                break
            }
        }
        catch {}
        Write-Host "Waiting for FastAPI..."
        Start-Sleep -Seconds 5
    }
    Write-Host "FastAPI healthy."

    Write-Host ""
    Write-Host "[4/5] Running Prisma DB Push..."
    docker compose exec backend `
        prisma db push `
        --schema=app/prisma/schema.prisma

    Write-Host ""
    Write-Host "[5/5] Checking Services..."
    docker ps
}

Write-Host ""
Write-Host "===================================="
Write-Host " MedMemory Ready ($Provider)"
Write-Host "===================================="
Write-Host ""

Write-Host "FastAPI API:"
Write-Host "http://localhost:8000"

Write-Host ""
Write-Host "Swagger Docs:"
Write-Host "http://localhost:8000/docs"

Write-Host ""
Write-Host "Qdrant Dashboard:"
Write-Host "http://localhost:6333/dashboard"

Write-Host ""
Write-Host "Postgres:"
Write-Host "localhost:5432"

if ($Provider -eq "ollama") {
    Write-Host ""
    Write-Host "Ollama:"
    Write-Host "http://localhost:11434"
}
else {
    Write-Host ""
    Write-Host "LLM & Embeddings:"
    Write-Host "Google Gemini API (configured via GEMINI_API_KEY in .env)"
}

Write-Host ""
Write-Host "Setup Complete!"

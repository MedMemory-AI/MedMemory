#!/bin/bash

# Run these CMD's,
#   chmod +x setup.sh
#   ./setup.sh

set -e

ENV_FILE=".env"
PLACEHOLDER_GEMINI_KEY="AQ.A*************5A"

create_default_env() {
    cat > "$ENV_FILE" <<'EOF'
APP_NAME=MedMemory AI Engine
API_V1_STR=/api/v1

ENV=development
PYTHONUNBUFFERED=1

MEDMEMORY_JWT_SECRET=medmemory-secret

LLM_PROVIDER=ollama
MEDMEMORY_LLM_TIMEOUT=60.0

OLLAMA_BASE_URL=http://ollama:11434
GEMINI_API_KEY=

MEDMEMORY_OLLAMA_MODEL=qwen2.5:3b
OLLAMA_EMBED_MODEL=mxbai-embed-large:latest

DATABASE_URL=postgresql://postgres:local_secret@postgres:5432/medmemory

MEDMEMORY_QDRANT_HOST=qdrant
MEDMEMORY_QDRANT_PORT=6333
MEDMEMORY_QDRANT_API_KEY=

SMTP_USERNAME=
SMTP_PASSWORD=
EOF
}

get_env_value() {
    local key="$1"
    if [ ! -f "$ENV_FILE" ]; then
        return 0
    fi
    awk -v k="$key" '
        BEGIN { FS = "=" }
        $0 ~ "^[[:space:]]*" k "[[:space:]]*=" {
            sub(/^[^=]*=/, "", $0)
            gsub(/\r/, "", $0)
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", $0)
            val = $0
        }
        END { print val }
    ' "$ENV_FILE"
}

upsert_env_value() {
    local key="$1"
    local value="$2"

    if [ ! -f "$ENV_FILE" ]; then
        create_default_env
    fi

    local tmp_file
    tmp_file="$(mktemp)"
    awk -v k="$key" -v v="$value" '
        BEGIN { updated = 0 }
        {
            line = $0
            gsub(/\r/, "", line)
            if (line ~ "^[[:space:]]*" k "[[:space:]]*=") {
                if (!updated) {
                    print k "=" v
                    updated = 1
                }
            } else {
                print line
            }
        }
        END {
            if (!updated) {
                print k "=" v
            }
        }
    ' "$ENV_FILE" > "$tmp_file"
    mv "$tmp_file" "$ENV_FILE"
}

echo ""
echo "===================================="
echo "  MedMemory Local Setup"
echo "===================================="
echo ""

if ! docker info >/dev/null 2>&1; then
    echo "Docker is not running."
    exit 1
fi

echo "Select LLM & Embedding Provider:"
echo "  1) Ollama (Local - qwen2.5:3b + mxbai-embed-large)"
echo "  2) Gemini (Cloud - Google Gemini API)"
echo ""

PROVIDER=""
while [ -z "$PROVIDER" ]; do
    read -r -p "Enter choice [1 or 2]: " choice
    choice_lower="$(printf '%s' "$choice" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
    case "$choice_lower" in
        1|ollama)
            PROVIDER="ollama"
            ;;
        2|gemini)
            PROVIDER="gemini"
            ;;
        *)
            echo "Invalid choice. Please enter 1 (Ollama) or 2 (Gemini)."
            ;;
    esac
done

echo ""
echo "Selected Provider: $PROVIDER"

if [ "$PROVIDER" = "gemini" ]; then
    existing_key="$(get_env_value "GEMINI_API_KEY")"
    if [ -n "$existing_key" ] && [ "$existing_key" != "$PLACEHOLDER_GEMINI_KEY" ]; then
        read -r -p "GEMINI_API_KEY is already set in .env. Press Enter to keep it, or paste a new key: " input_key
        input_key="$(printf '%s' "$input_key" | tr -d '\r' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
        GEMINI_KEY="${input_key:-$existing_key}"
    else
        GEMINI_KEY=""
        while [ -z "$GEMINI_KEY" ]; do
            read -r -p "Enter your GEMINI_API_KEY: " input_key
            GEMINI_KEY="$(printf '%s' "$input_key" | tr -d '\r' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
            if [ -z "$GEMINI_KEY" ]; then
                echo "GEMINI_API_KEY cannot be empty when using Gemini."
            fi
        done
    fi
    upsert_env_value "LLM_PROVIDER" "gemini"
    upsert_env_value "GEMINI_API_KEY" "$GEMINI_KEY"
    upsert_env_value "COMPOSE_PROFILES" ""
else
    upsert_env_value "LLM_PROVIDER" "ollama"
    upsert_env_value "COMPOSE_PROFILES" "ollama"
fi

echo "Updated $ENV_FILE with LLM_PROVIDER=$PROVIDER"
echo ""

if [ "$PROVIDER" = "ollama" ]; then
    echo "[1/7] Starting containers (including Ollama)..."
    docker compose --profile ollama up -d --build

    echo ""
    echo "[2/7] Waiting for Ollama healthcheck..."
    until [ "$(docker inspect -f '{{.State.Health.Status}}' medmemory-ollama)" = "healthy" ]
    do
        echo "Waiting for Ollama..."
        sleep 5
    done
    echo "Ollama is healthy."

    echo "[3/7] Checking Chat Model..."
    if ! docker exec medmemory-ollama ollama list | grep -q "^qwen2.5:3b"; then
        docker exec medmemory-ollama ollama pull qwen2.5:3b
    else
        echo "qwen2.5:3b already installed."
    fi

    echo "[4/7] Checking Embedding Model..."
    if ! docker exec medmemory-ollama ollama list | grep -q "^mxbai-embed-large"; then
        docker exec medmemory-ollama ollama pull mxbai-embed-large
    else
        echo "mxbai-embed-large already installed."
    fi

    echo "[5/7] Waiting for FastAPI..."
    until [ "$(docker inspect -f '{{.State.Health.Status}}' medmemory-backend)" = "healthy" ]
    do
        echo "Waiting for FastAPI..."
        sleep 5
    done
    echo "FastAPI healthy."

    echo ""
    echo "[6/7] Running Prisma DB Push..."
    docker compose exec backend sh -c \
      "prisma db push --schema=app/prisma/schema.prisma"

    echo ""
    echo "[7/7] Checking Services..."
    docker ps
else
    echo "[1/5] Starting containers (without Ollama)..."
    docker compose up -d --build

    echo ""
    echo "[2/5] Skipping Ollama image & model downloads (using Gemini for LLM & Embeddings)."

    echo ""
    echo "[3/5] Waiting for FastAPI..."
    until [ "$(docker inspect -f '{{.State.Health.Status}}' medmemory-backend)" = "healthy" ]
    do
        echo "Waiting for FastAPI..."
        sleep 5
    done
    echo "FastAPI healthy."

    echo ""
    echo "[4/5] Running Prisma DB Push..."
    docker compose exec backend sh -c \
      "prisma db push --schema=app/prisma/schema.prisma"

    echo ""
    echo "[5/5] Checking Services..."
    docker ps
fi

echo ""
echo "===================================="
echo " MedMemory Ready ($PROVIDER)"
echo "===================================="
echo ""

echo "FastAPI API:"
echo "http://localhost:8000"

echo ""
echo "Swagger Docs:"
echo "http://localhost:8000/docs"

echo ""
echo "Qdrant Dashboard:"
echo "http://localhost:6333/dashboard"

echo ""
echo "Postgres:"
echo "localhost:5432"

if [ "$PROVIDER" = "ollama" ]; then
    echo ""
    echo "Ollama:"
    echo "http://localhost:11434"
else
    echo ""
    echo "LLM & Embeddings:"
    echo "Google Gemini API (configured via GEMINI_API_KEY in .env)"
fi

echo ""
echo "Setup Complete!"

echo ""
echo "Useful Commands"
echo "---------------"
echo "docker compose logs -f backend"
if [ "$PROVIDER" = "ollama" ]; then
    echo "docker compose logs -f ollama"
fi
echo "docker compose down"
echo "docker compose restart backend"

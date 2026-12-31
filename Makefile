.PHONY: up down reset logs test eval mcp-check
up:     ; docker compose up -d --build --wait
down:   ; docker compose down
reset:  ; docker compose down -v && docker compose up -d --build --wait
logs:   ; docker compose logs -f
test:   ; cd ai && python -m pytest -q tests && cd ../backend && python -m pytest -q tests
eval:   ; docker compose run --rm eval
mcp-check: ; docker compose run --rm -T mcp python mcp_check.py

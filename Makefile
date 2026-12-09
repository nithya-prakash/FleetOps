.DEFAULT_GOAL := help

help:  ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*## "}{printf "  %-10s %s\n",$$1,$$2}'

init:  ## venv from uv.lock, .env from the example, broker logins and device keys
	uv sync --frozen --all-extras
	test -f .env || cp .env.example .env
	uv run python scripts/provision.py

up:  ## build and start Mosquitto, control plane, 3 edge agents, Prometheus
	docker compose up -d --build

demo:  ## the whole lifecycle against the running stack
	uv run python scripts/demo.py

down:  ## stop the stack (keeps data)
	docker compose down

reset:  ## stop the stack and delete its data
	docker compose down -v

lint:  ## ruff
	uv run ruff check . && uv run ruff format --check .

test:  ## tests without a broker
	uv run pytest -q

test-mqtt:  ## also the real-broker tests (needs `docker compose up -d mosquitto`)
	set -a && . ./.env && set +a && FLEETOPS_TEST_MQTT_HOST=127.0.0.1 FLEETOPS_TEST_MQTT_PORT=11883 uv run pytest -q

#!/bin/sh
set -e  # Exit on any error

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8283}"

# Function to wait for PostgreSQL to be ready
wait_for_postgres() {
    until pg_isready -U "${POSTGRES_USER:-letta}" -h localhost; do
        echo "Waiting for PostgreSQL to be ready..."
        sleep 2
    done
}

# Check if we're configured for external Postgres.
# Either LETTA_PG_URI or all five separate variables select it (see letta/settings.py).
pg_parts=0
for value in "$LETTA_PG_HOST" "$LETTA_PG_PORT" "$LETTA_PG_USER" "$LETTA_PG_PASSWORD" "$LETTA_PG_DB"; do
    if [ -n "$value" ]; then
        pg_parts=$((pg_parts + 1))
    fi
done

if [ -n "$LETTA_PG_URI" ]; then
    echo "External Postgres configuration detected, using env var LETTA_PG_URI"
elif [ "$pg_parts" -eq 5 ]; then
    echo "External Postgres configuration detected, using LETTA_PG_HOST and related env vars"
elif [ "$pg_parts" -gt 0 ]; then
    echo "ERROR: Incomplete Postgres configuration." >&2
    echo "Set LETTA_PG_URI, or all of LETTA_PG_HOST, LETTA_PG_PORT, LETTA_PG_USER, LETTA_PG_PASSWORD and LETTA_PG_DB." >&2
    exit 1
else
    echo "No external Postgres configuration detected, starting internal PostgreSQL..."
    if [ "$POSTGRES_PASSWORD" = "letta" ]; then
        echo "ERROR: POSTGRES_PASSWORD is set to the public default. Choose another value or leave it unset." >&2
        exit 1
    fi
    if [ -z "$POSTGRES_PASSWORD" ]; then
        POSTGRES_PASSWORD="$(od -An -N32 -tx1 /dev/urandom | tr -d ' \n')"
    fi
    export POSTGRES_PASSWORD
    db_user="${POSTGRES_USER:-letta}"
    db_name="${POSTGRES_DB:-letta}"

    # Start PostgreSQL using the base image's entrypoint script, reachable only from inside the container
    /usr/local/bin/docker-entrypoint.sh postgres -c listen_addresses=localhost &

    # Wait for PostgreSQL to be ready
    wait_for_postgres

    # An existing data directory keeps its old password, so set the current one over the local socket
    psql -q -v ON_ERROR_STOP=1 -v role="$db_user" -U "$db_user" -d "$db_name" <<'SQL'
\getenv password POSTGRES_PASSWORD
ALTER ROLE :"role" PASSWORD :'password';
SQL

    # Set default connection URI for internal postgres
    export LETTA_PG_URI="postgresql://${db_user}:${POSTGRES_PASSWORD}@localhost:5432/${db_name}"
    echo "Using internal PostgreSQL"
fi

# Attempt database migration
echo "Attempting to migrate database..."
if ! alembic upgrade head; then
    echo "ERROR: Database migration failed!"
    echo "Please check your database connection and try again."
    echo "If the problem persists, check the logs for more details."
    exit 1
fi
echo "Database migration completed successfully."

# Set permissions for tool execution directory if configured
if [ -n "$LETTA_SANDBOX_MOUNT_PATH" ]; then
    if ! chmod 777 "$LETTA_SANDBOX_MOUNT_PATH"; then
        echo "ERROR: Failed to set permissions for tool execution directory at: $LETTA_SANDBOX_MOUNT_PATH"
        echo "Please check that the directory exists and is accessible"
        exit 1
    fi
fi

# If ADE is enabled, add the --ade flag to the command
CMD="letta server --host $HOST --port $PORT"
if [ "${SECURE:-false}" = "true" ]; then
    CMD="$CMD --secure"
fi

# Start OpenTelemetry Collector in the background
if [ -n "$CLICKHOUSE_ENDPOINT" ] && [ -n "$CLICKHOUSE_PASSWORD" ]; then
    echo "Starting OpenTelemetry Collector with Clickhouse export..."
    CONFIG_FILE="/etc/otel/config-clickhouse.yaml"
else
    echo "Starting OpenTelemetry Collector with file export only..."
    CONFIG_FILE="/etc/otel/config-file.yaml"
fi

/usr/local/bin/otelcol-contrib --config "$CONFIG_FILE" &
OTEL_PID=$!

# Function to cleanup processes on exit
cleanup() {
    echo "Shutting down..."
    kill $OTEL_PID
    wait $OTEL_PID
}
trap cleanup EXIT

echo "Starting Letta Server at http://$HOST:$PORT..."
echo "Executing: $CMD"
exec $CMD

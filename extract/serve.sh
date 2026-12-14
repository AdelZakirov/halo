# Sourced: start_server <model dir> <log> serves the model with vLLM on this job's GPU as "m" and sets port and
# server (its pid) once it answers.
start_server() {
    port=$((20000 + RANDOM % 20000))
    vllm serve "$1" --served-model-name m --port $port --max-model-len 8192 --gpu-memory-utilization 0.85 \
        > "$2" 2>&1 &
    server=$!
    until curl -sf localhost:$port/v1/models > /dev/null; do
        kill -0 $server 2> /dev/null || { echo "vLLM exited"; tail -20 "$2"; exit 1; }
        sleep 5
    done
}

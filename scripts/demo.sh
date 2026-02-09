#!/usr/bin/env bash
# Demo: ingest sample docs, ask 3 questions (including time query).
# Run with backend at http://localhost:8000 (docker compose up -d backend ...)

set -e
BASE="${BASE_URL:-http://localhost:8000}"

echo "=== 1. Ingest sample text file ==="
echo "This is a sample policy document. Our company policy states that all employees must take breaks every 2 hours. The last update was in January 2025. We also have a transcript from the last meeting: In the last 5 minutes we discussed Q4 goals." > /tmp/sample.txt
curl -s -X POST "$BASE/api/ingest" -F "file=@/tmp/sample.txt" | jq .
TASK_ID=$(curl -s -X POST "$BASE/api/ingest" -F "file=@/tmp/sample.txt" | jq -r '.task_id')
echo "Task ID: $TASK_ID"
sleep 2
curl -s "$BASE/api/ingest/$TASK_ID" | jq .

echo ""
echo "=== 2. Stream ingest (transcript with timestamps) ==="
curl -s -X POST "$BASE/api/stream/ingest" \
  -H "Content-Type: application/json" \
  -d '[{"text": "Speaker A: Welcome. In the last 5 minutes we covered the budget.", "timestamp": 0}, {"text": "Speaker B: Thanks. Next we will discuss timeline.", "timestamp": 60}]' | jq .

echo ""
echo "=== 3. List docs ==="
curl -s "$BASE/api/docs" | jq '.[0]'

echo ""
echo "=== 4. Retrieve (debug) ==="
curl -s -X POST "$BASE/api/retrieve" -H "Content-Type: application/json" \
  -d '{"query": "What is the company policy on breaks?"}' | jq '.chunks | length'

echo ""
echo "=== 5. Chat (non-stream) ==="
CHAT=$(curl -s -X POST "$BASE/api/chat/new" | jq -r '.chat_id')
curl -s -X POST "$BASE/api/chat" -H "Content-Type: application/json" \
  -d "{\"chat_id\": \"$CHAT\", \"message\": \"What is the company policy on breaks?\"}" | jq '.answer, .citations'

echo ""
echo "=== 6. Time query: summarize last 5 minutes ==="
curl -s -X POST "$BASE/api/retrieve" -H "Content-Type: application/json" \
  -d '{"query": "Summarize the last 5 minutes", "time_range_minutes_ago": 5}' | jq '.query, (.chunks | length)'

echo ""
echo "=== 7. Health ==="
curl -s "$BASE/health" | jq .
echo "Done."

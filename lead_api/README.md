# Lead Scoring API

Scores a lead as Hot / Warm / Cold using Perplexity (people_search + web_search).
Logic comes from `test4.py` (20/24 correct on the labeled sample).

## Run
    pip install -r requirements.txt
    export PERPLEXITY_API_KEY=...   # Perplexity
    export API_TOKEN=...            # shared secret clients send as X-API-Key
    uvicorn app:app --port 8000

## Endpoints
- `GET /health`
- `POST /score` - body `{"name","email","website"}`
- `POST /score/batch` - body `{"leads":[...]}`, max 50

Each lead costs roughly $0.005 in Perplexity usage.

## Example
    curl -X POST localhost:8000/score -H "X-API-Key: $API_TOKEN" \
      -H "Content-Type: application/json" \
      -d '{"name":"Harshal","email":"harshal.jain@kapiva.in","website":"kapiva.in"}'

## Tests (offline, no API key needed)
    pytest

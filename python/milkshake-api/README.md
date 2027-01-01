# Milkshake API

A tiny FastAPI app for ordering milkshakes, with idempotency keys, cursor pagination and rate limits.

## Running

From this folder:

```bash
uv run uvicorn main:app --reload
```

Then open http://localhost:8000/docs.

## Notes

**Where `orders` comes from:** it starts as `[]` and `POST /orders` appends to it. There's no database, so everything resets on restart.

**`has_more`:** we fetch `limit + 1` orders. If the extra one exists, there's another page. If not, `next_cursor` is `null` and the client can stop.

**`idempotency_keys.get(key)`:** `.get()` returns `None` for a missing key, where `[key]` would raise a `KeyError`. Missing is the normal case: it means this is a new order.

**`hits`:** maps each IP to `(window number, request count)`. The count resets when a new window starts, and requests over the limit get a 429.

**`window = int(now // WINDOW)`:** divides the time in seconds by 60 and rounds down, which gives a minute number. Same number means same minute.

**`last_window, count = hits.get(ip, (window, 0))`:** gets the saved pair and splits it into two variables. New clients get the default, a count of 0 in the current window.

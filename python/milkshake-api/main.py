import time
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from pydantic import BaseModel

RATE_LIMIT = 10  # requests per client...
WINDOW = 60  # ...per this many seconds

# Everything lives in memory, so it resets on restart.
orders = []
idempotency_keys = {}  # key -> the order it created
hits = {}  # client ip -> (window number, request count)


class Milkshake(BaseModel):
    flavor: str
    size: Literal["small", "medium", "large"] = "medium"


class Order(Milkshake):
    id: int


async def rate_limit(request: Request):
    ip = request.client.host
    now = time.time()
    window = int(now // WINDOW)
    last_window, count = hits.get(ip, (window, 0))
    if last_window != window:
        count = 0
    if count >= RATE_LIMIT:
        retry_after = int(WINDOW - now % WINDOW) + 1
        raise HTTPException(429, "Too many requests", {"Retry-After": str(retry_after)})
    hits[ip] = (window, count + 1)


app = FastAPI(dependencies=[Depends(rate_limit)])


@app.post("/orders", status_code=201)
async def create_order(shake: Milkshake, idempotency_key: Annotated[str, Header()]) -> Order:
    order = idempotency_keys.get(idempotency_key)
    if order:
        if order.model_dump(exclude={"id"}) != shake.model_dump():
            raise HTTPException(422, "Idempotency-Key already used for a different order")
        return order  # a retry: return the original, don't make another

    order = Order(id=len(orders) + 1, **shake.model_dump())
    orders.append(order)
    idempotency_keys[idempotency_key] = order
    return order


@app.get("/orders")
async def list_orders(cursor: int = 0, limit: Annotated[int, Query(ge=1, le=100)] = 10):
    # The cursor is the id of the last order the client saw.
    page = [o for o in orders if o.id > cursor][: limit + 1]  # one extra to check for more
    has_more = len(page) > limit
    page = page[:limit]
    return {"orders": page, "next_cursor": page[-1].id if has_more else None}

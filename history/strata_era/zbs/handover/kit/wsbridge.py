import asyncio, websockets
async def up(ws, w):
    try:
        async for m in ws:
            if m:
                w.write(m); await w.drain()
    except Exception:
        pass
async def h(ws):
    r, w = await asyncio.open_connection("127.0.0.1", 22)
    t = asyncio.create_task(up(ws, w))
    try:
        while True:
            d = await r.read(65536)
            if not d:
                break
            await ws.send(d)
    except Exception:
        pass
    t.cancel(); w.close()
async def main():
    async with websockets.serve(h, "127.0.0.1", 2222, max_size=None):
        await asyncio.Future()
asyncio.run(main())

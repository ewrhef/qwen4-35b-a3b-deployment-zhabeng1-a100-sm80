import asyncio, json, subprocess, websockets

async def handler(ws):
    async for msg in ws:
        try:
            req = json.loads(msg)
            cmd = req.get("cmd", "")
            timeout = int(req.get("timeout", 600))
            p = await asyncio.create_subprocess_shell(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL)
            try:
                out, _ = await asyncio.wait_for(p.communicate(), timeout=timeout)
                rc = p.returncode
            except asyncio.TimeoutError:
                p.kill(); out = b"[timeout]"; rc = 124
            await ws.send(json.dumps({"rc": rc, "out": out.decode("utf-8", "replace")}))
        except Exception as e:
            await ws.send(json.dumps({"rc": 1, "out": "EXEC_ERROR: %r" % (e,)}))

async def main():
    async with websockets.serve(handler, "127.0.0.1", 2224, max_size=None):
        await asyncio.Future()

asyncio.run(main())

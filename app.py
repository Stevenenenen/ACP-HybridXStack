"""Serve the predictor locally. Load models on demand."""
from pathlib import Path
from http.client import HTTPConnection, HTTPException as HTTPProtocolError
import socket
import subprocess
import time
import threading
import sys

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
import traceback
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parent
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

busy = threading.Lock()
stage = 'Ready'


class Record(BaseModel):
    id: str = Field(min_length=1, max_length=256, pattern=r'^[^\x00-\x1f\x7f]+$')
    sequence: str = Field(min_length=5, max_length=1022, pattern=r'^[ACDEFGHIKLMNPQRSTVWY]+$')


class Batch(BaseModel):
    records: list[Record] = Field(min_length=1, max_length=500)


@app.middleware('http')
async def local_only(request: Request, call_next):
    from fastapi.responses import JSONResponse
    if request.method == 'POST':
        origin = request.headers.get('origin')
        if origin and origin != 'http://' + request.headers.get('host', ''):
            return JSONResponse({'detail': 'Cross-origin submissions are disabled.'}, status_code=403)
        if request.headers.get('content-type', '').split(';')[0] != 'application/json':
            return JSONResponse({'detail': 'Use JSON.'}, status_code=415)
        length = request.headers.get('content-length', '')
        if not length.isdigit() or len(length) > 8 or int(length) > 2097152:
            return JSONResponse({'detail': 'Check input size.'}, status_code=413)
    response = await call_next(request)
    response.headers['Cache-Control'] = 'no-store'
    response.headers['X-Frame-Options'] = 'DENY'
    return response


def report(message):
    global stage
    stage = message
    print(message, flush=True)


@app.get('/api/status')
async def status():
    return {'busy': busy.locked(), 'stage': stage}


@app.post('/api/predict')
def run(batch: Batch):
    if not busy.acquire(blocking=False):
        raise HTTPException(409, 'A local prediction is already in progress.')
    try:
        report('Starting local inference')
        from predictor.engine import predict
        return predict([r.model_dump() for r in batch.records], report)
    except Exception as exc:
        traceback.print_exc()
        message = 'Prediction failed. Check the local console for details.'
        if isinstance(exc, FileNotFoundError):
            message = 'Local weights are missing. Check checkpoints and ACP_HF_CACHE.'
        if 'out of memory' in str(exc).lower():
            message = 'Insufficient memory. Close other GPU applications or restart with ACP_DEVICE=cpu.'
        raise HTTPException(503, message) from None
    finally:
        report('Ready')
        busy.release()


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="interface")


def open_when_ready(server, port):
    """Start the desktop client only after the bound HTTP server is ready."""
    url = f"http://127.0.0.1:{port}/"
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if server.should_exit:
            return
        if server.started:
            conn = HTTPConnection("127.0.0.1", port, timeout=1)
            try:
                conn.request("HEAD", "/")
                if conn.getresponse().status == 200:
                    break
            except (OSError, HTTPProtocolError):
                pass
            finally:
                conn.close()
        time.sleep(0.2)
    else:
        print(f"Homepage not ready. Check the console and open {url}", flush=True)
        return

    if server.should_exit:
        return
    # Keep the UI runtime and the ML runtime in separate processes.
    print("Opening the predictor window...", flush=True)
    try:
        status = subprocess.call([
            sys.executable, "-B", "-u", str(ROOT / "desktop.py"), str(port)
        ], cwd=ROOT)
    except OSError as exc:
        print(f"Could not start the desktop window ({exc}).", flush=True)
        status = 1
    if status == 0:
        server.should_exit = True
    elif not server.should_exit:
        print(f"Desktop window unavailable. Open {url} in a browser.", flush=True)


if __name__ == "__main__":
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", 8765))
        except OSError:
            sock.bind(("127.0.0.1", 0))
        addr = f"http://127.0.0.1:{sock.getsockname()[1]}/"
        print(f"ACP-HybridXStack | Local predictor | {addr}", flush=True)
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, use_colors=False))
        if "--no-browser" not in sys.argv:
            threading.Thread(target=open_when_ready, args=(server, sock.getsockname()[1]),
                             name="desktop-launch", daemon=True).start()
        server.run(sockets=[sock])


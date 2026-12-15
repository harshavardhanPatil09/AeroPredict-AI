"""Serve the local dashboard and one independent replay per WebSocket."""
import asyncio
import csv
import io
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend import inference as ai

app = FastAPI(title="AeroPredict", version="1.0")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
DB = Path("artifacts/replays.sqlite3")


def validate(unit, cycle, fault):
    if unit not in ai.indices or not 1 <= cycle <= len(ai.indices[unit]):
        raise HTTPException(404, "Unknown engine or cycle")
    if fault and fault not in ai.sensors:
        raise HTTPException(422, "Unknown sensor")


@app.get("/api/engines")
def fleet():
    items = []
    for unit, rows in ai.indices.items():
        cycle = 240 if unit == 7 else round(.72 * len(rows))
        items.append(dict(unit=unit, length=len(rows), cycle=cycle,
                          median=ai.trajectory(unit)[cycle-1][1]))
    return dict(engines=items, sensors=ai.sensors, version=ai.version, cap=ai.config["cap"])


@app.get("/api/engines/{unit}")
def snapshot(unit: int, cycle: int, fault: int = 0):
    validate(unit, cycle, fault)
    return dict(current=ai.frame(unit, cycle, fault),
                history=ai.trajectory(unit, fault)[:cycle])


@app.get("/api/engines/{unit}/explanation")
def explanation(unit: int, cycle: int, fault: int = 0):
    validate(unit, cycle, fault)
    return ai.explain(unit, cycle, fault)


@app.get("/api/models/metrics")
def metrics():
    return ai.comparisons()


@app.websocket("/ws/telemetry")
async def stream(ws: WebSocket, unit: int, cycle: int, fault: int = 0, speed: int = 1):
    try:
        validate(unit, cycle, fault)
        if speed not in (1, 2, 4):
            raise HTTPException(422)
    except HTTPException:
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        for step in range(cycle+1, len(ai.indices[unit])+1):
            await asyncio.sleep(1 / speed)
            await ws.send_json(await run_in_threadpool(ai.frame, unit, step, fault))
        await ws.close()
    except WebSocketDisconnect:
        pass


def database():
    db = sqlite3.connect(DB)
    db.execute("""CREATE TABLE IF NOT EXISTS snapshots (
      id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP, payload TEXT)""")
    return db


@app.post("/api/reports")
def save(unit: int, cycle: int, fault: int = 0):
    validate(unit, cycle, fault)
    report = dict(**ai.frame(unit, cycle, fault), version=ai.version, dataset="FD001",
                  cap=ai.config["cap"], sensors=ai.sensors)
    with closing(database()) as db, db:
        return db.execute("INSERT INTO snapshots(payload) VALUES (?)", (json.dumps(report),)).lastrowid


@app.get("/api/reports")
def reports():
    with closing(database()) as db:
        return [dict(id=i, created=t, **json.loads(p)) for i,t,p in
                db.execute("SELECT * FROM snapshots ORDER BY id DESC")]


@app.get("/api/export")
def export(unit: int, cycle: int, fault: int = 0):
    validate(unit, cycle, fault)
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["dataset","model","engine","cycle","offline_sensor","cap","low","median","high"])
    for i, values in enumerate(ai.trajectory(unit, fault)[:cycle], 1):
        writer.writerow(["FD001", ai.version, unit, i, fault or "", ai.config["cap"], *values])
    return Response(out.getvalue(), media_type="text/csv", headers={
        "Content-Disposition": f'attachment; filename="FD001-{unit:03d}-cycle-{cycle}.csv"'})


if Path("frontend/dist").exists():
    app.mount("/", StaticFiles(directory="frontend/dist", html=True), name="dashboard")

"""Serve the local dashboard and one independent replay per WebSocket."""
import asyncio
import csv
import io
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from fastapi import Depends, Query, Request, FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend import inference as ai, scenarios
from src.sensor_csv import MAX_BYTES

app = FastAPI(title="AeroPredict", version="1.0")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
DB = Path("artifacts/replays.sqlite3")


def pick(dataset: str = "FD001", variant: str = "quantile"):
    if dataset not in ai.DATASETS or variant not in ai.DASHBOARD_MODELS:
        raise HTTPException(422, "Unknown dataset or model")
    if variant == "quantile" and dataset != "FD001":
        raise HTTPException(422, "Calibration is only available for FD001")
    try:
        return ai.replay(dataset, variant)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(503, "Check the development files and saved checkpoints") from exc


def validate(model, unit, cycle, fault):
    if unit not in model.data or not 1 <= cycle <= len(model.data[unit][0]):
        raise HTTPException(404, "Unknown engine or cycle")
    if fault not in ai.SCENARIOS and fault not in ai.sensors:
        raise HTTPException(422, "Unknown sensor or fault")


@app.get("/api/sample.csv")
def sample_csv(model=Depends(pick)):
    return Response(scenarios.sample(model), media_type="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={model.dataset}-sample.csv"})


@app.post("/api/predict")
async def predict_csv(request: Request, model=Depends(pick)):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "CSV must be at most 512 KB.")
        body.extend(chunk)
    return await run_in_threadpool(scenarios.upload, model, body)


@app.get("/api/scenario")
def simulate(unit: int, cycle: int, duration: int = Query(30, ge=1),
             noise: float = Query(0, ge=0, le=1), loss: int = Query(0, ge=0, le=100),
             offline: list[int] = Query([]), model=Depends(pick)):
    validate(model, unit, cycle, 0)
    return scenarios.experiment(model, unit, cycle, noise, loss, offline, duration)


@app.get("/api/engines")
def fleet(model=Depends(pick)):
    items = []
    for unit, (values, _) in model.data.items():
        cycle = 240 if unit == 7 and model.dataset == "FD001" else round(.72 * len(values))
        items.append(dict(unit=unit, length=len(values), cycle=cycle,
                          median=model.trajectory(unit)[cycle-1][1]))
    return dict(engines=items, sensors=ai.sensors, version=model.version, cap=model.cap,
                windows=sum(e["length"] for e in items), window=model.window)


@app.get("/api/engines/{unit}")
def snapshot(unit: int, cycle: int, fault: int = 0, model=Depends(pick)):
    validate(model, unit, cycle, fault)
    return dict(current=model.frame(unit, cycle, fault), readings=model.readings(unit, fault)[:cycle],
                history=model.trajectory(unit, fault)[:cycle])


@app.get("/api/engines/{unit}/explanation")
def explanation(unit: int, cycle: int, fault: int = 0, model=Depends(pick)):
    validate(model, unit, cycle, fault)
    return model.explain(unit, cycle, fault)


@app.get("/api/models/metrics")
def metrics(dataset: str = "FD001", target: str = "capped"):
    if dataset not in ai.DATASETS or target not in ("capped", "full"):
        raise HTTPException(422, "Unknown comparison")
    try:
        return ai.comparisons(dataset, target)
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(503, "Check the development files and saved checkpoints") from exc


@app.get("/api/research/{name}")
def research(name: str):
    files = {"experiments": "experiments/report.md", "seeds": "experiments/seeds.csv",
             "endpoints": "benchmark/results.md", "robustness": "reliability/report.md",
             "ablations": "experiments/ablation.csv", "targets": "experiments/targets.csv"}
    if name not in files:
        raise HTTPException(404, "Unknown research report")
    path = Path("artifacts") / files[name]
    return Response(path.read_bytes(), media_type="text/csv" if path.suffix == ".csv" else "text/markdown",
                    headers={"Content-Disposition": f'attachment; filename="AeroPredict-{name}{path.suffix}"'})


@app.websocket("/ws/telemetry")
async def stream(ws: WebSocket, unit: int, cycle: int, fault: int = 0, speed: int = 1,
                 dataset: str = "FD001", variant: str = "quantile"):
    try:
        model = await run_in_threadpool(pick, dataset, variant)
        validate(model, unit, cycle, fault)
        if speed not in (1, 2, 4):
            raise HTTPException(422)
    except HTTPException:
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        for step in range(cycle+1, len(model.data[unit][0])+1):
            await asyncio.sleep(1 / speed)
            await ws.send_json(await run_in_threadpool(model.frame, unit, step, fault))
        await ws.close()
    except WebSocketDisconnect:
        pass


def database():
    db = sqlite3.connect(DB)
    db.execute("""CREATE TABLE IF NOT EXISTS snapshots (
      id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP, payload TEXT)""")
    return db


@app.post("/api/reports")
def save(unit: int, cycle: int, fault: int = 0, model=Depends(pick)):
    validate(model, unit, cycle, fault)
    report = dict(**model.frame(unit, cycle, fault), cap=model.cap, sensors=ai.sensors)
    with closing(database()) as db, db:
        return db.execute("INSERT INTO snapshots(payload) VALUES (?)", (json.dumps(report),)).lastrowid


@app.get("/api/reports")
def reports():
    with closing(database()) as db:
        return [dict(id=i, created=t, **json.loads(p)) for i,t,p in
                db.execute("SELECT * FROM snapshots ORDER BY id DESC")]


@app.get("/api/export")
def export(unit: int, cycle: int, fault: int = 0, model=Depends(pick)):
    validate(model, unit, cycle, fault)
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["dataset","model","engine","cycle","scenario","cap","low","estimate","high",
                     *[f"S{s}_z" for s in ai.sensors]])
    scenario = ai.SCENARIOS.get(fault, f"S{fault} offline")
    for i, values in enumerate(model.trajectory(unit, fault)[:cycle], 1):
        writer.writerow([model.dataset, model.version, unit, i, scenario, model.cap, *values,
                         *model.readings(unit, fault)[i-1]])
    return Response(out.getvalue(), media_type="text/csv", headers={
        "Content-Disposition": f'attachment; filename="{model.dataset}-{unit:03d}-cycle-{cycle}.csv"'})


if Path("frontend/dist").exists():
    app.mount("/", StaticFiles(directory="frontend/dist", html=True), name="dashboard")

import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ChartNoAxesColumn,
  Layers,
  Bookmark,
  Download,
  Play,
  Pause,
  StepForward,
  RotateCcw,
  Search,
  ChevronRight,
  Wind,
  SlidersHorizontal,
  Check,
  ArrowUpRight,
} from "lucide-react";
import "@fontsource-variable/inter";
import "./style.css";
import { Trend, Turbine } from "./visuals";

type Unit = { unit: number; length: number; cycle: number; median: number };
type Fleet = {
  engines: Unit[];
  version: string;
  sensors: number[];
  cap: number;
};
type Frame = {
  unit: number;
  cycle: number;
  low: number;
  high: number;
  median: number;
  readings: (number | null)[];
  settings: number[];
  fault: number;
};
type Snapshot = { current: Frame; history: number[][] };
type Report = Frame & { id: number; created: string; version: string };
type Scores = Record<
  string,
  { RMSE: number; MAE: number; Bias: number; PHM: number }
>;

const label = (id: number) => "ENG-" + String(id).padStart(3, "0");
const fmt = (v: number) => v.toFixed(1);
const status = (v: number) =>
  v <= 30 ? "Priority" : v <= 60 ? "Watch" : "Routine";

const names: Record<number, string> = {
  2: "LP compressor temperature",
  3: "HP compressor temperature",
  4: "LP turbine temperature",
  7: "HP compressor pressure",
  8: "Fan speed",
  9: "Core speed",
  11: "Static pressure",
  12: "Fuel flow ratio",
  13: "Corrected fan speed",
  14: "Corrected core speed",
  15: "Bypass ratio",
  17: "Bleed enthalpy",
  20: "HP turbine coolant",
  21: "LP turbine coolant",
};

async function api<T>(url: string, method = "GET"): Promise<T> {
  const r = await fetch("/api/" + url, { method });
  if (!r.ok) throw Error("Request failed: " + r.status);
  return r.json();
}

const pages = ["Fleet monitor", "Model comparison", "Reports"];

function LogoMark() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <circle cx="8" cy="8" r="6.25" stroke="currentColor" strokeWidth="1.4" />
      <circle cx="8" cy="8" r="1.75" fill="currentColor" />
      <path
        d="M8 2.2C9.5 4 9.5 5.6 8 6.4M13.8 8C12 9.5 10.4 9.5 9.6 8M8 13.8C6.5 12 6.5 10.4 8 9.6M2.2 8C4 6.5 5.6 6.5 6.4 8"
        stroke="currentColor"
        strokeWidth="1.35"
        strokeLinecap="round"
      />
    </svg>
  );
}

function App() {
  const [fleet, setFleet] = useState<Fleet>();
  const [page, setPage] = useState(0);
  const [snap, setSnap] = useState<Snapshot>();
  const [selection, select] = useState({ unit: 7, cycle: 240, fault: 0 });
  const [playing, play] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [error, setError] = useState("");
  const [tab, setTab] = useState(0);
  const [search, searchFor] = useState("");
  const [pending, setPending] = useState(false);
  const [saved, setSaved] = useState("");
  const [reports, setReports] = useState<Report[]>([]);
  const [scores, setScores] = useState<Scores>();
  const [impact, setImpact] = useState<number[]>();

  const fail = () => {
    setError("Connection failed. Check the local API and retry");
    play(false);
  };

  const f = snap?.current;
  const unit = fleet?.engines.find((e) => e.unit === selection.unit);
  const key = f ? f.unit + "-" + f.cycle + "-" + f.fault : "";
  const params = f
    ? "unit=" + f.unit + "&cycle=" + f.cycle + "&fault=" + f.fault
    : "";

  useEffect(() => {
    api<Fleet>("engines").then(setFleet).catch(fail);
  }, []);

  useEffect(() => {
    let active = true;
    setPending(true);
    api<Snapshot>(
      `engines/${selection.unit}?cycle=${selection.cycle}&fault=${selection.fault}`,
    )
      .then((data) => {
        if (active) {
          setPending(false);
          setSnap(data);
          setError("");
        }
      })
      .catch(() => {
        if (active) fail();
      });
    return () => {
      active = false;
    };
  }, [selection]);

  function jump(unitId: number, cycle: number, fault = 0) {
    play(false);
    setSnap(undefined);
    setImpact(undefined);
    select({ unit: unitId, cycle, fault });
    setPage(0);
  }

  useEffect(() => {
    if (!playing || !unit || !f) return;
    let active = true;
    const ws = new WebSocket(
      (location.protocol === "https:" ? "wss://" : "ws://") +
        location.host +
        "/ws/telemetry?" +
        params +
        "&speed=" +
        speed,
    );
    ws.onmessage = (ev) => {
      if (!active) return;
      const frame: Frame = JSON.parse(ev.data);
      setSnap(
        (prev) =>
          prev && {
            current: frame,
            history: [...prev.history, [frame.low, frame.median, frame.high]],
          },
      );
      if (frame.cycle === unit.length) play(false);
    };
    ws.onclose = (ev) => {
      if (active) {
        play(false);
        if (ev.code !== 1000) fail();
      }
    };
    return () => {
      active = false;
      ws.close();
    };
  }, [playing, speed, selection]);

  useEffect(() => {
    let active = true;
    setImpact(undefined);
    if (tab === 1 && f && !playing && page === 0)
      api<number[]>("engines/" + f.unit + "/explanation?" + params)
        .then((v) => {
          if (active) setImpact(v);
        })
        .catch(fail);
    return () => {
      active = false;
    };
  }, [key, tab, playing, page]);

  useEffect(() => {
    if (page === 1) api<Scores>("models/metrics").then(setScores).catch(fail);
    if (page === 2) api<Report[]>("reports").then(setReports).catch(fail);
  }, [page]);

  const engines =
    fleet?.engines.map((e) =>
      e.unit === f?.unit ? { ...e, cycle: f.cycle, median: f.median } : e,
    ) ?? [];

  const results = engines.filter((e) =>
    label(e.unit).toLowerCase().includes(search.toLowerCase()),
  );

  const go = (i: number) => {
    play(false);
    setPage(i);
  };

  const s8Idx = fleet ? fleet.sensors.indexOf(8) : -1;
  const s4Idx = fleet ? fleet.sensors.indexOf(4) : -1;
  const fanSpeed = f && s8Idx >= 0 ? f.readings[s8Idx] : null;
  const coreTemp = f && s4Idx >= 0 ? f.readings[s4Idx] : null;

  return (
    <>
      <header>
        <div className="wrap top">
          <button className="logo" onClick={() => go(0)}>
            <span className="logoMark">
              <LogoMark />
            </span>
            AeroPredict
            <span className="logoTag">FD001</span>
          </button>
          <nav>
            {[Activity, ChartNoAxesColumn, Layers].map((Icon, i) => (
              <button
                key={i}
                className={page === i ? "active" : ""}
                onClick={() => go(i)}
              >
                <Icon size={16} strokeWidth={1.5} />
                {pages[i]}
              </button>
            ))}
          </nav>
          <div className="mode">
            <span className="modeDot" />
            Simulation
          </div>
        </div>
      </header>
      <main className="wrap">
        <div className="heading">
          <div>
            <h1>{pages[page]}</h1>
            <p>NASA C-MAPSS FD001 validation fleet</p>
          </div>
          {!page && f && (
            <div className="actions">
              <button
                className="btn"
                onClick={() => {
                  play(false);
                  api("reports?" + params, "POST")
                    .then(() => setSaved(key))
                    .catch(fail);
                }}
                disabled={saved === key}
              >
                {saved === key ? (
                  <Check size={16} strokeWidth={1.5} />
                ) : (
                  <Bookmark size={16} strokeWidth={1.5} />
                )}
                {saved === key ? "Saved" : "Save snapshot"}
              </button>
              <a className="btn btnPrimary" href={"/api/export?" + params}>
                <Download size={16} strokeWidth={1.5} />
                Export CSV
              </a>
            </div>
          )}
        </div>

        {error && (
          <div role="alert">
            <span>{error}</span>
            <button className="btn" onClick={() => location.reload()}>
              Retry
            </button>
          </div>
        )}

        {!fleet && !error && <p>Loading engine histories…</p>}

        {!page && fleet && (
          <div className="layout">
            <aside className="panel">
              <div className="fleetTitle">
                <h2>
                  Engines <small>{engines.length}</small>
                </h2>
                <span>RUL (cycles)</span>
              </div>
              <label className="search">
                <Search size={16} strokeWidth={1.5} />
                <input
                  aria-label="Search engines"
                  placeholder="Search"
                  value={search}
                  onChange={(e) => searchFor(e.target.value)}
                />
              </label>
              <div className="engineList">
                {results.map((e) => (
                  <button
                    key={e.unit}
                    aria-pressed={selection.unit === e.unit}
                    onClick={() => jump(e.unit, e.cycle)}
                  >
                    <span className={"dot " + status(e.median)} />
                    <div>
                      {label(e.unit)}
                      <small>Cycle {e.cycle}</small>
                    </div>
                    <strong>{fmt(e.median)}</strong>
                    <ChevronRight size={16} strokeWidth={1.5} />
                  </button>
                ))}
                {!results.length && <p className="p-4">No matching engines</p>}
              </div>
              <div className="legend">
                {["Routine", "Watch", "Priority"].map((s) => (
                  <span key={s}>
                    <i className={"dot " + s} />
                    {s}
                  </span>
                ))}
              </div>
            </aside>

            {f && snap && unit ? (
              <section className="workspace">
                <div className="panel">
                  <div className="hero">
                    <Turbine
                      playing={playing}
                      speed={speed}
                      fanSpeed={fanSpeed}
                      coreTemp={coreTemp}
                      fault={f.fault}
                      status={status(f.median)}
                    />
                    <div className="heroText">
                      <div className="flex items-center gap-3">
                        <h2>{label(f.unit)}</h2>
                        <span className={"badge " + status(f.median)}>
                          {status(f.median)} review
                        </span>
                      </div>
                      <p className="heroLabel">Estimated remaining life</p>
                      <div className="value">
                        {f.median.toFixed(2)}
                        <span>cycles</span>
                      </div>
                      <div className="interval">
                        <Activity size={16} strokeWidth={1.5} />
                        90% interval{" "}
                        <b>
                          {f.low.toFixed(2)} – {f.high.toFixed(2)}
                        </b>{" "}
                        cycles
                      </div>
                      <div className="bayMeta">
                        <span>
                          Rotor{" "}
                          <b>
                            {f.fault === 8
                              ? "S8 offline"
                              : playing
                                ? `Active · ${speed}×`
                                : "Idle"}
                          </b>
                        </span>
                        <span>
                          N1 <b>{fanSpeed !== null ? fanSpeed.toFixed(2) : "—"}</b>
                        </span>
                        <span>
                          EGT <b>{coreTemp !== null ? coreTemp.toFixed(2) : "—"}</b>
                        </span>
                      </div>
                    </div>
                  </div>
                  <div className="controls">
                    <button
                      className="iconBtn"
                      aria-label="Reset replay"
                      title="Reset replay"
                      onClick={() => jump(f.unit, 1, f.fault)}
                    >
                      <RotateCcw size={16} strokeWidth={1.5} />
                    </button>
                    <button
                      className="play"
                      aria-label={playing ? "Pause" : "Play"}
                      disabled={pending || f.cycle === unit.length}
                      onClick={() => play(!playing)}
                    >
                      {playing ? (
                        <Pause size={16} strokeWidth={1.5} fill="currentColor" />
                      ) : (
                        <Play size={16} strokeWidth={1.5} fill="currentColor" />
                      )}
                    </button>
                    <button
                      className="iconBtn"
                      aria-label="Next cycle"
                      title="Next cycle"
                      disabled={pending || f.cycle === unit.length}
                      onClick={() => jump(f.unit, f.cycle + 1, f.fault)}
                    >
                      <StepForward size={16} strokeWidth={1.5} />
                    </button>
                    <input
                      type="range"
                      aria-label="Observed cycle"
                      min={1}
                      max={unit.length}
                      value={pending ? selection.cycle : f.cycle}
                      onInput={(e) => {
                        play(false);
                        setPending(true);
                        select({
                          unit: f.unit,
                          cycle: +e.currentTarget.value,
                          fault: f.fault,
                        });
                      }}
                    />
                    <span>
                      Cycle <b>{f.cycle}</b> / {unit.length}
                    </span>
                    <select
                      aria-label="Speed"
                      value={speed}
                      onChange={(e) => setSpeed(+e.target.value)}
                    >
                      {[1, 2, 4].map((n) => (
                        <option key={n} value={n}>
                          {n}×
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="detail">
                  <div className="panel chart">
                    <div className="chartHead">
                      <h2>Remaining life trend</h2>
                    </div>
                    <div className="keys">
                      <span>Median RUL</span>
                      <span>90% interval</span>
                    </div>
                    <Trend history={snap.history} />
                    <p className="chartFoot">
                      Quantile CNN-GRU · Target capped at {fleet.cap} cycles
                    </p>
                  </div>

                  <div className="panel sensor">
                    <div className="tabs">
                      {["Sensors", "AI explanation"].map((t, i) => (
                        <button
                          key={t}
                          className={tab === i ? "active" : ""}
                          onClick={() => {
                            setTab(i);
                            if (i === 1) play(false);
                          }}
                        >
                          {t}
                        </button>
                      ))}
                    </div>
                    <label className="fault">
                      <SlidersHorizontal size={16} strokeWidth={1.5} />
                      Fault
                      <select
                        aria-label="Sensor fault"
                        value={f.fault}
                        onChange={(e) => jump(f.unit, f.cycle, +e.target.value)}
                      >
                        <option value={0}>None</option>
                        {fleet.sensors.map((s) => (
                          <option key={s} value={s}>
                            S{s} offline
                          </option>
                        ))}
                      </select>
                    </label>
                    {tab === 0 ? (
                      <>
                        <p className="sensorSub">
                          Standardized readings · {14 - Number(!!f.fault)}/14
                          active
                        </p>
                        <div className="scroll">
                          {fleet.sensors.map((s, i) => {
                            const val = f.readings[i];
                            return (
                              <div
                                className={
                                  val === null
                                    ? "reading readingOffline"
                                    : "reading"
                                }
                                key={s}
                              >
                                <b>S{s}</b>
                                <span>{names[s]}</span>
                                <strong>
                                  {val !== null ? val.toFixed(2) : "Offline"}
                                </strong>
                              </div>
                            );
                          })}
                        </div>
                      </>
                    ) : (
                      <>
                        <p className="sensorSub">
                          {playing
                            ? "Pause to explain this prediction"
                            : impact
                              ? "Impact vs. mean readings (cycles)"
                              : "Calculating contributions…"}
                        </p>
                        <div className="scroll">
                          {impact &&
                            fleet.sensors
                              .map((s, i) => ({ s, v: impact[i] }))
                              .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
                              .map(({ s, v }) => (
                                <div
                                  key={s}
                                  className="reading"
                                  title={names[s]}
                                >
                                  <b>S{s}</b>
                                  <span>
                                    <i
                                      className="bar"
                                      style={{
                                        width:
                                          (Math.abs(v) * 100) /
                                            Math.max(
                                              0.001,
                                              ...impact.map(Math.abs),
                                            ) +
                                          "%",
                                        background:
                                          v > 0 ? "#16a34a" : "#2563eb",
                                      }}
                                    />
                                  </span>
                                  <strong>
                                    {v > 0 ? "+" : ""}
                                    {v.toFixed(2)}
                                  </strong>
                                </div>
                              ))}
                        </div>
                      </>
                    )}
                  </div>
                </div>

                <p className="note">
                  {f.fault
                    ? "S" + f.fault + " is unavailable throughout this replay. "
                    : ""}
                  Nominal intervals apply to capped RUL. Sensor contributions
                  describe model behavior. Review bands are illustrative:
                  priority ≤30, watch ≤60, routine above 60 cycles.
                </p>
              </section>
            ) : (
              <p>Loading prediction…</p>
            )}
          </div>
        )}

        {page === 1 && scores && (
          <section className="panel tablePanel">
            <h2>FD001 validation results</h2>
            <p>
              3,160 windows · 15 engines · 125-cycle cap · Lower error is better
            </p>
            <table>
              <thead>
                <tr>
                  {["Model", "RMSE", "MAE", "Bias", "PHM sum"].map((s) => (
                    <th key={s}>{s}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Object.entries(scores)
                  .sort((a, b) => a[1].RMSE - b[1].RMSE)
                  .map(([name, m]) => (
                    <tr key={name}>
                      <td>
                        {name}
                        {name === "Quantile GRU" && (
                          <span className="modelTag">In use</span>
                        )}
                      </td>
                      {[m.RMSE, m.MAE, m.Bias, m.PHM].map((n, i) => (
                        <td key={i}>{n.toFixed(2)}</td>
                      ))}
                    </tr>
                  ))}
              </tbody>
            </table>
            <p>
              The fleet monitor uses the quantile model for prediction
              intervals. The other models estimate a single value. PHM sums
              cover all validation windows.
            </p>
          </section>
        )}

        {page === 2 && (
          <section className="panel tablePanel">
            <h2>Saved snapshots</h2>
            <p>Stored on this computer · Times in UTC</p>
            {reports.length ? (
              <table>
                <thead>
                  <tr>
                    {[
                      "Engine",
                      "Cycle",
                      "Median",
                      "90% interval",
                      "Fault",
                      "Saved",
                      "Replay",
                    ].map((s) => (
                      <th key={s}>{s}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {reports.map((r) => (
                    <tr key={r.id}>
                      <td>{label(r.unit)}</td>
                      <td>{r.cycle}</td>
                      <td>{fmt(r.median)}</td>
                      <td>
                        {fmt(r.low)} – {fmt(r.high)}
                      </td>
                      <td>{r.fault ? "S" + r.fault : "None"}</td>
                      <td>{r.created}</td>
                      <td>
                        <button
                          className="btn"
                          onClick={() => jump(r.unit, r.cycle, r.fault)}
                        >
                          Open <ArrowUpRight size={16} strokeWidth={1.5} />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <button className="btn mt-6" onClick={() => go(0)}>
                Select an engine to save a snapshot
              </button>
            )}
          </section>
        )}

        <footer>
          <Wind size={16} strokeWidth={1.5} /> Simulated engine histories ·
          Research use only
          <span>{fleet?.version}</span>
        </footer>
      </main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<App />);

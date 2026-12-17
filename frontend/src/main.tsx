import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  LayoutDashboard,
  FileUp,
  ScanLine,
  FlaskConical,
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
  Moon,
  Sun,
  SlidersHorizontal,
  Check,
  ArrowUpRight,
} from "lucide-react";
import "@fontsource-variable/inter";
import "./style.css";
import { Trend, Turbine, Signal, DarkMode } from "./visuals";

import { Upload, Inspect, Lab } from "./workspace";
import { Overview } from "./Overview";
export type Unit = {
  unit: number;
  length: number;
  cycle: number;
  median: number;
};
type Fleet = {
  engines: Unit[];
  version: string;
  sensors: number[];
  cap: number | null;
  window: number;
  windows: number;
};
type Frame = {
  unit: number;
  cycle: number;
  low: number | null;
  high: number | null;
  dataset: string;
  variant?: string;
  median: number;
  readings: (number | null)[];
  settings: number[];
  fault: number;
};
export type Snapshot = {
  current: Frame;
  history: (number | null)[][];
  readings: (number | null)[][];
};
type Report = Frame & { id: number; created: string; version: string };
type Scores = Record<
  string,
  { RMSE: number; MAE: number; Bias: number; PHM: number }
>;

const label = (id: number) => "ENG-" + String(id).padStart(3, "0");
const fmt = (v: number) => v.toFixed(1);
const status = (v: number) =>
  v <= 30 ? "Priority" : v <= 60 ? "Watch" : "Routine";

import { names } from "./sensors";
async function api<T>(url: string, method = "GET"): Promise<T> {
  const r = await fetch("/api/" + url, { method });
  if (!r.ok) throw Error("Request failed: " + r.status);
  return r.json();
}

const models: Record<string, string> = {
  quantile: "Calibrated CNN-GRU",
  selected: "Hybrid · capped",
  full: "Hybrid · full",
};
const faults: Record<number, string> = {
  0: "None",
  "-1": "10% random loss",
  "-2": "30% random loss",
  "-3": "10-cycle blackout",
  "-4": "Noise · 0.2 SD",
};
const faultName = (n: number) => faults[n] ?? "S" + n + " offline";
type Scope = {
  page?: number;
  target?: string;
  dataset: string;
  variant: string;
  start?: { unit: number; cycle: number; fault: number };
};
const pages = [
  "Fleet monitor",
  "Models",
  "Reports",
  "Overview",
  "CSV prediction",
  "Diagnostics",
  "What-if lab",
];

function LogoMark() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 16 16"
      fill="none"
      aria-hidden="true"
    >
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
  const [dark, setDark] = useState(() => {
    try {
      return localStorage.getItem("aeropredict.theme") === "dark";
    } catch {
      return false;
    }
  });
  useEffect(() => {
    try {
      localStorage.setItem("aeropredict.theme", dark ? "dark" : "light");
    } catch {
      // The toggle still works when browser storage is disabled.
    }
  }, [dark]);
  const [scope, setScope] = useState<Scope>({
    dataset: "FD001",
    variant: "quantile",
  });
  return (
    <DarkMode.Provider value={dark}>
      <div className="appShell" data-theme={dark ? "dark" : "light"}>
        <Dashboard key={JSON.stringify(scope)} scope={scope} change={setScope}
          dark={dark} toggleTheme={() => setDark(value => !value)} />
      </div>
    </DarkMode.Provider>
  );
}

function Dashboard({
  dark,
  toggleTheme,
  scope,
  change,
}: {
  scope: Scope;
  change: (s: Scope) => void;
  dark: boolean;
  toggleTheme: () => void;
}) {
  const { dataset, variant } = scope;
  const query = "dataset=" + dataset + "&variant=" + variant;
  const [sensor, setSensor] = useState(0);
  const [target, setTarget] = useState(
    scope.target ?? (variant === "full" ? "full" : "capped"),
  );
  const [capacity, setCapacity] = useState(3);
  const [ordering, setOrdering] = useState("id");
  const [queue, setQueue] = useState(false);
  const calibrated = variant === "quantile";
  const [fleet, setFleet] = useState<Fleet>();
  const [page, setPage] = useState(scope.page ?? 3);
  const [snap, setSnap] = useState<Snapshot>();
  const [selection, select] = useState(
    scope.start ?? { unit: 0, cycle: 1, fault: 0 },
  );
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
    ? query + "&unit=" + f.unit + "&cycle=" + f.cycle + "&fault=" + f.fault
    : "";

  useEffect(() => {
    let active = true;
    api<Fleet>("engines?" + query)
      .then((data) => {
        if (!active) return;
        setFleet(data);
        const first = page === 3
          ? data.engines.reduce((a, b) => a.median <= b.median ? a : b)
          : data.engines[0];
        select(
          scope.start ?? { unit: first.unit, cycle: first.cycle, fault: 0 },
        );
      })
      .catch(() => {
        if (active) fail();
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    if (!selection.unit) return;
    setPending(true);
    api<Snapshot>(
      `engines/${selection.unit}?${query}&cycle=${selection.cycle}&fault=${selection.fault}`,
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
            readings: [...prev.readings, frame.readings],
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
    let active = true;
    if (page === 1) {
      setScores(undefined);
      api<Scores>("models/metrics?dataset=" + dataset + "&target=" + target)
        .then((d) => {
          if (active) setScores(d);
        })
        .catch(() => {
          if (active) fail();
        });
    }
    if (page === 2) api<Report[]>("reports").then(setReports).catch(fail);
    return () => {
      active = false;
    };
  }, [page, target]);

  const engines =
    fleet?.engines.map((e) =>
      e.unit === f?.unit ? { ...e, cycle: f.cycle, median: f.median } : e,
    ) ?? [];

  const ranked = [...engines].sort((a, b) => a.median - b.median);
  const results = (ordering === "priority" ? ranked : engines).filter((e) =>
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
          <button className="logo" onClick={() => go(3)}>
            <span className="logoMark">
              <LogoMark />
            </span>
            AeroPredict
            <span className="logoTag">{dataset}</span>
          </button>
          <nav>
            {[3, 0, 4, 5, 6, 1, 2].map((i) => {
              const Icon = [
                Activity,
                ChartNoAxesColumn,
                Layers,
                LayoutDashboard,
                FileUp,
                ScanLine,
                FlaskConical,
              ][i];
              return (
                <button
                  key={i}
                  className={page === i ? "active" : ""}
                  onClick={() => go(i)}
                >
                  <Icon size={16} strokeWidth={1.5} />
                  {pages[i]}
                </button>
              );
            })}
          </nav>
          <div className="headerTools">
            <button className="themeToggle" type="button" aria-label="Dark mode"
              aria-pressed={dark} title={dark ? "Switch to light mode" : "Switch to dark mode"}
              onClick={toggleTheme}>
              {dark ? <Sun size={18} /> : <Moon size={18} />}
            </button>
            <div className="mode">
              <span className="modeDot" />
              Simulation
            </div>
          </div>
        </div>
      </header>
      <main className={page === 3 ? "wrap overview" : "wrap"}>
        <div className="heading">
          <div>
            <h1>{page === 3 ? "Fleet overview" : pages[page]}</h1>
            <p>NASA C-MAPSS · {page === 3 && fleet
              ? fleet.engines.length + " simulated engines"
              : dataset + " simulated fleet"}</p>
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

        {page !== 2 && (
          <div className="toolbar">
            <label>
              Dataset
              <select
                aria-label="Dataset"
                value={dataset}
                onChange={(e) =>
                  change({
                    page,
                    target,
                    dataset: e.target.value,
                    variant:
                      e.target.value === "FD001"
                        ? "quantile"
                        : variant === "quantile"
                          ? "selected"
                          : variant,
                  })
                }
              >
                {["FD001", "FD002", "FD003", "FD004"].map((d) => (
                  <option key={d}>{d}</option>
                ))}
              </select>
            </label>
            {page !== 1 ? (
              <label>
                Model
                <select
                  aria-label="Prediction model"
                  value={variant}
                  onChange={(e) =>
                    change({
                      dataset,
                      page,
                      variant: e.target.value,
                      start: f
                        ? { unit: f.unit, cycle: f.cycle, fault: f.fault }
                        : undefined,
                    })
                  }
                >
                  {Object.entries(models)
                    .filter(([k]) => dataset === "FD001" || k !== "quantile")
                    .map(([k, v]) => (
                      <option key={k} value={k}>
                        {v}
                      </option>
                    ))}
                </select>
              </label>
            ) : (
              <label>
                Reference
                <select
                  value={target}
                  onChange={(e) => setTarget(e.target.value)}
                >
                  <option value="capped">125-cycle cap</option>
                  <option value="full">Full RUL</option>
                </select>
              </label>
            )}
            {fleet && page !== 3 && (
              <span className="summary">
                {fleet.engines.length} engines ·{" "}
                {fleet.windows.toLocaleString()} cycles
              </span>
            )}
            {!page && fleet && (
              <button
                className="btn"
                aria-expanded={queue}
                onClick={() => setQueue(!queue)}
              >
                Review queue · {capacity}
              </button>
            )}
          </div>
        )}
        {page === 3 && fleet && (
          <Overview
            ranked={ranked} cap={fleet.cap} snap={snap} playing={playing}
            speed={speed} fanSpeed={fanSpeed} coreTemp={coreTemp}
            pending={pending} cursor={selection.cycle}
            toggle={() => play(!playing)} monitor={() => go(0)}
            choose={(item) => {
              play(false);
              setSnap(undefined);
              setPending(true);
              select({ unit: item.unit, cycle: item.cycle, fault: 0 });
            }}
            seek={(cycle) => {
              play(false);
              setPending(true);
              select({ ...selection, cycle });
            }}
          />
        )}
        {page === 4 && fleet && (
          <Upload query={query} sensors={fleet.sensors} />
        )}
        {(page === 5 || page === 6) && fleet && snap && f && unit && (
          <>
            <div className="pick">
              Engine{" "}
              <select
                aria-label="Engine"
                value={f.unit}
                onChange={(e) => {
                  const item = engines.find((u) => u.unit === +e.target.value)!;
                  select({ unit: item.unit, cycle: item.cycle, fault: 0 });
                }}
              >
                {engines.map((e) => (
                  <option key={e.unit} value={e.unit}>
                    {label(e.unit)}
                  </option>
                ))}
              </select>
              Cycle {f.cycle} / {unit.length}
              <input
                type="range"
                aria-label="Analysis cycle"
                value={f.cycle}
                min={1}
                max={unit.length}
                onChange={(e) =>
                  select({
                    unit: f.unit,
                    cycle: +e.target.value,
                    fault: f.fault,
                  })
                }
              />
            </div>
            {page === 5 ? (
              <Inspect
                snap={snap}
                length={engines.find(e=>e.unit===f.unit)!.length}
                sensors={fleet.sensors}
                cap={fleet.cap}
                fault={faultName(f.fault)}
              />
            ) : (
              <Lab
                query={query}
                unit={f.unit}
                cycle={f.cycle}
                sensors={fleet.sensors}
              />
            )}
          </>
        )}
        {!page && queue && fleet && (
          <section className="panel queue">
            <div>
              <h2>Simulated review queue</h2>
              <p>
                Lowest estimated life first at the displayed positions.
                Illustrative only.
              </p>
            </div>
            <label>
              Capacity{" "}
              <select
                aria-label="Review capacity"
                value={capacity}
                onChange={(e) => setCapacity(+e.target.value)}
              >
                {[1, 3, 5, 10].map((n) => (
                  <option key={n}>{n}</option>
                ))}
              </select>
            </label>
            <div className="queueList">
              {ranked.slice(0, capacity).map((e, i) => (
                <button
                  key={e.unit}
                  onClick={() => {
                    jump(e.unit, e.cycle, e.unit === f?.unit ? f.fault : 0);
                    setQueue(false);
                  }}
                >
                  <small>{i + 1}</small> {label(e.unit)}{" "}
                  <strong>{fmt(e.median)} cycles</strong>
                </button>
              ))}
            </div>
          </section>
        )}
        {error && (
          <div role="alert">
            <span>{error}</span>
            <button className="btn" onClick={() => location.reload()}>
              Retry
            </button>
          </div>
        )}

        {!fleet && !error && <p>Loading {dataset} engine histories…</p>}

        {!page && fleet && (
          <div className="layout">
            <aside className="panel">
              <div className="fleetTitle">
                <h2>
                  Engines <small>{engines.length}</small>
                </h2>
                <select
                  aria-label="Engine order"
                  value={ordering}
                  onChange={(e) => setOrdering(e.target.value)}
                >
                  <option value="id">Engine ID</option>
                  <option value="priority">Lowest RUL</option>
                </select>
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
                    onClick={() =>
                      jump(e.unit, e.cycle, e.unit === f?.unit ? f.fault : 0)
                    }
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
                        {f.low !== null && f.high !== null ? (
                          <>
                            90% interval{" "}
                            <b>
                              {f.low.toFixed(2)} – {f.high.toFixed(2)}
                            </b>{" "}
                            cycles
                          </>
                        ) : (
                          "Experimental · Point estimate only"
                        )}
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
                          S8 z{" "}
                          <b>{fanSpeed !== null ? fanSpeed.toFixed(2) : "—"}</b>
                        </span>
                        <span>
                          S4 z{" "}
                          <b>{coreTemp !== null ? coreTemp.toFixed(2) : "—"}</b>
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
                        <Pause
                          size={16}
                          strokeWidth={1.5}
                          fill="currentColor"
                        />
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
                      <h2>
                        {sensor ? "Sensor history" : "Remaining life trend"}
                      </h2>
                      <select
                        aria-label="Chart signal"
                        value={sensor}
                        onChange={(e) => setSensor(Number(e.target.value))}
                      >
                        <option value={0}>RUL</option>
                        {fleet.sensors.map((n) => (
                          <option key={n} value={n}>
                            S{n}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="keys">
                      <span>
                        {sensor
                          ? names[sensor]
                          : calibrated
                            ? "Median RUL"
                            : "Estimated RUL"}
                      </span>
                      {!sensor && calibrated && <span>90% interval</span>}
                    </div>
                    {sensor ? (
                      <Signal
                        values={snap.readings.map(
                          (row) => row[fleet.sensors.indexOf(sensor)],
                        )}
                        name={"S" + sensor}
                      />
                    ) : (
                      <Trend history={snap.history} />
                    )}
                    <p className="chartFoot">
                      {sensor
                        ? "Standardized values · Gaps represent unavailable readings"
                        : models[variant] +
                          " · " +
                          fleet.window +
                          " cycles of history"}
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
                        {Object.entries(faults).map(([id, text]) => (
                          <option key={id} value={id}>
                            {text}
                          </option>
                        ))}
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
                          Standardized readings ·{" "}
                          {f.readings.filter((v) => v !== null).length}/14
                          active
                        </p>
                        <div className="scroll">
                          {fleet.sensors.map((s, i) => {
                            const val = f.readings[i];
                            return (
                              <button
                                onClick={() => setSensor(s)}
                                aria-pressed={sensor === s}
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
                              </button>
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
                    ? faultName(f.fault) + " applied to this replay. "
                    : ""}
                  {calibrated
                    ? "Nominal intervals apply to capped RUL."
                    : "Experimental seed 42. Missing readings use the training mean."}{" "}
                  Sensor contributions describe model behavior. Review bands are
                  illustrative: priority ≤30, watch ≤60, routine above 60
                  cycles.
                </p>
              </section>
            ) : (
              <p>Loading prediction…</p>
            )}
          </div>
        )}

        {page === 1 && !scores && !error && (
          <p>Scoring clean engine histories…</p>
        )}
        {page === 1 && scores && (
          <section className="panel tablePanel">
            <h2>{dataset} validation results</h2>
            <p>
              {target === "full" ? "Full remaining life" : "125-cycle cap"} ·
              Clean histories · Lower error is better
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
                        {name ===
                          (calibrated ? "Quantile GRU" : models[variant]) && (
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
              Hybrid rows use seed 42. The capped model uses 50 cycles and the
              full model uses 30. Their scores reflect both differences. PHM
              sums cover all validation windows. Positive bias indicates
              overestimation.
            </p>
          </section>
        )}

        {page === 2 && (
          <section className="panel tablePanel">
            <h2>Performance reports</h2>
            <div className="downloads">
              {Object.entries({
                experiments: "Optimization report",
                endpoints: "Test endpoints",
                robustness: "Sensor robustness",
                seeds: "Seed runs · CSV",
                ablations: "Ablations · CSV",
                targets: "Training targets · CSV",
              }).map(([name, title]) => (
                <a key={name} className="btn" href={"/api/research/" + name}>
                  <Download size={15} />
                  {title}
                </a>
              ))}
            </div>
            <h2>Saved snapshots</h2>
            <p>Stored on this computer · Times in UTC</p>
            {reports.length ? (
              <table>
                <thead>
                  <tr>
                    {[
                      "Engine",
                      "Cycle",
                      "Model",
                      "Estimate",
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
                      <td>
                        {r.dataset} / {label(r.unit)}
                      </td>
                      <td>{r.cycle}</td>
                      <td>{models[r.variant ?? "quantile"]}</td>
                      <td>{fmt(r.median)}</td>
                      <td>
                        {r.low === null || r.high === null
                          ? "—"
                          : fmt(r.low) + " – " + fmt(r.high)}
                      </td>
                      <td>{faultName(r.fault)}</td>
                      <td>{r.created}</td>
                      <td>
                        <button
                          className="btn"
                          onClick={() => {
                            const v = r.variant ?? "quantile";
                            if (dataset === r.dataset && variant === v)
                              jump(r.unit, r.cycle, r.fault);
                            else
                              change({
                                dataset: r.dataset,
                                variant: v,
                                start: {
                                  unit: r.unit,
                                  cycle: r.cycle,
                                  fault: r.fault,
                                },
                              });
                          }}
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
      </main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<App />);

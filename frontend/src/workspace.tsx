import { useEffect, useState } from "react";
import { ArrowUpRight, FileUp, ChevronRight } from "lucide-react";
import { Turbine, Trend, Signal } from "./visuals";
import type { Unit, Snapshot } from "./main";
import { names } from "./sensors";

const id = (v: number) => "ENG-" + String(v).padStart(3, "0");
const fixed = (x: number) => x.toFixed(2);
const signed = (x: number) => (x > 0 ? "+" : "") + fixed(x);

export function Overview({
  ranked,
  open,
  go,
}: {
  ranked: Unit[];
  open: (u: number, c: number) => void;
  go: (p: number) => void;
}) {
  const counts = [
    ranked.filter((e) => e.median <= 30).length,
    ranked.filter((e) => e.median > 30 && e.median <= 60).length,
    ranked.filter((e) => e.median > 60).length,
  ];
  const colors = ["#da4758", "#e79a26", "#139570"];
  const pct = (n: number) => (100 * n) / ranked.length + "%";

  return (
    <div className="desk">
      <section className="brief">
        <Turbine
          playing={false}
          speed={1}
          fanSpeed={null}
          coreTemp={null}
          fault={0}
          status="Routine"
        />
        <div>
          <small>FLEET SNAPSHOT</small>
          <h2>{ranked.length} engines</h2>
          <p>
            Average estimated life ·{" "}
            {fixed(ranked.reduce((s, e) => s + e.median, 0) / ranked.length)}{" "}
            cycles
          </p>
          <button className="btn" onClick={() => go(0)}>
            Open fleet monitor <ArrowUpRight size={16} />
          </button>
        </div>
      </section>
      <section className="sheet">
        <h2>Review status</h2>
        <div className="band">
          {counts.map((c, i) => (
            <div key={i} style={{ width: pct(c), background: colors[i] }} />
          ))}
        </div>
        {["Priority", "Watch", "Routine"].map((k, i) => (
          <div className="lineItem" key={k}>
            <i style={{ background: colors[i] }} />
            {k}
            <small>{["≤ 30", "31–60", "> 60"][i]} cycles</small>
            <b>{counts[i]}</b>
          </div>
        ))}
      </section>
      <section className="sheet">
        <h2>Shortest estimated life</h2>
        <p>Choose an engine to inspect its replay.</p>
        {ranked.slice(0, 5).map((e) => (
          <button
            key={e.unit}
            className="lineItem"
            onClick={() => open(e.unit, e.cycle)}
          >
            <strong>{id(e.unit)}</strong>
            <small>Cycle {e.cycle}</small>
            <b>{fixed(e.median)} cycles</b>
            <ChevronRight size={15} />
          </button>
        ))}
      </section>
      <section className="sheet">
        <h2>Explore the model</h2>
        {[
          [4, "Predict from CSV", "Try a sample or your own sensor readings"],
          [
            5,
            "Inspect diagnostics",
            "Compare estimates with historical outcomes",
          ],
          [
            6,
            "Run a what-if scenario",
            "Combine outages, noise and missing data",
          ],
        ].map(([p, t, d]) => (
          <button className="shortcut" key={p} onClick={() => go(Number(p))}>
            <span>
              {t}
              <small>{d}</small>
            </span>
            <ArrowUpRight size={17} />
          </button>
        ))}
        <p>
          Simulated histories at individual replay positions. Review bands are
          illustrative.
        </p>
      </section>
    </div>
  );
}

type Result = {
  history: Snapshot["history"];
  unit: number;
  impacts: number[];
  version: string;
};
export function Upload({
  query,
  sensors,
}: {
  query: string;
  sensors: number[];
}) {
  const [file, setFile] = useState<File>(),
    [result, setResult] = useState<Result>(),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  async function run(sample = false) {

    setBusy(true);
    setError("");
    setResult(undefined);
    try {
      let source = file;
      if (sample) {
        const response = await fetch("/api/sample.csv?" + query);
        if (!response.ok) throw Error("Sample unavailable.");
        source = new File([await response.blob()], "Sample.csv");
        setFile(source);
      }
      if (!source) return;
      if (source.size > 524288) throw Error("Choose a CSV smaller than 512 KB.");
      const response = await fetch("/api/predict?" + query, {
        method: "POST",
        headers: { "Content-Type": "text/csv" },
        body: source,
      });
      const data = await response.json();
      if (!response.ok) throw Error(data.detail || "Check the sample format.");
      setResult(data);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  const row = result?.history.at(-1);
  return (
    <div className="desk">
      <section className="sheet">
        <h2>Predict remaining life</h2>
        <p>
          Use raw C-MAPSS readings for the selected dataset. Select the model
          before choosing a file.
        </p>
        <button className="btn" disabled={busy} onClick={() => run(true)}>Run sample prediction</button>
        <a className="shortcut" href={"/api/sample.csv?" + query}>
          Download sample CSV <ArrowUpRight size={16} />
        </a>
        <label className="filebox">
          <FileUp />
          {file?.name || "Choose a CSV file"}
          <input
            type="file"
            accept=".csv"
            disabled={busy}
            onChange={(e) => {
              setFile(e.target.files?.[0]);
              setResult(undefined);
              setError("");
            }}
          />
        </label>
        <p>
          One engine · 1–500 consecutive cycles starting at 1 · 512 KB maximum.
          Files are processed in memory.
        </p>
        <button
          className="btn btnPrimary"
          disabled={!file || busy}
          onClick={() => run()}
        >
          {busy ? "Predicting…" : "Generate prediction"}
        </button>
        {error && (
          <p role="alert" style={{ color: "#bc3144" }}>
            {error}
          </p>
        )}
      </section>
      <section className="sheet" aria-live="polite">
        {result && row ? (
          <>
            <h2>
              {id(result.unit)} · Cycle {result.history.length}
            </h2>
            <h3>{fixed(row[1]!)} cycles</h3>
            <p>
              {row[0] != null
                ? "Nominal 90% interval " +
                  fixed(row[0]) +
                  " – " +
                  fixed(row[2]!)
                : "Point estimate"}{" "}
              · {result.version}
            </p>
            <Trend history={result.history} />
            <h2>Largest sensor contributions</h2>
            {result.impacts
              .map((v, i) => ({ v, n: sensors[i] }))
              .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
              .slice(0, 4)
              .map(({ v, n }) => (
                <div className="lineItem" key={n}>
                  S{n} · {names[n]}
                  <b>{signed(v)} cycles</b>
                </div>
              ))}
            <p>
              Integrated Gradients relative to standardized zero. Contributions
              describe model influence.
            </p>
          </>
        ) : (
          <>
            <h2>CSV format</h2>
            <p>
              Include 26 numeric columns in this order. Leave out failure dates
              and remaining-life labels.
            </p>
            {[
              "unit · positive engine ID",
              "cycle · consecutive observation number",
              "setting1 to setting3 · operating conditions",
              "s1 to s21 · raw sensor readings",
            ].map((v) => (
              <div key={v} className="lineItem">
                {v}
              </div>
            ))}
            <p>
              Upload the sample unchanged to reproduce a fleet prediction. Other
              engine types or units can produce unreliable estimates.
            </p>
          </>
        )}
      </section>
    </div>
  );
}

const groups: Record<string, number[]> = {
  Fan: [8, 13, 15],
  Compressor: [2, 3, 7, 11, 14],
  Core: [9, 12, 17],
  Turbine: [4, 20, 21],
};
export function Inspect({
  snap,
  length,
  sensors,
  cap,
  fault,
}: {
  snap: Snapshot;
  length: number;
  sensors: number[];
  cap: number | null;
  fault: string;
}) {
  const [n, pick] = useState(8);
  const series = snap.readings.map((row) => row[sensors.indexOf(n)]);
  const actual = snap.history.map((_, i) =>
    Math.min(cap ?? Infinity, length - i - 1),
  );
  const errors = snap.history.map((r, i) => r[1]! - actual[i]);
  const mae = errors.reduce((s, e) => s + Math.abs(e), 0) / errors.length;
  const current = series.at(-1);
  return (
    <div className="desk">
      <section className="sheet">
        <h2>Actual vs predicted life</h2>
        <p>
          Historical evaluation · {fault === "None" ? "Clean inputs" : fault} ·{" "}
          {cap ? "Actual capped at 125 cycles" : "Full remaining life"}
        </p>
        <div className="readout">
          <span>
            Actual<b>{actual.at(-1)}</b>
          </span>
          <span>
            Predicted<b>{fixed(snap.current.median)}</b>
          </span>
          <span>
            Error<b>{signed(errors.at(-1)!)}</b>
          </span>
        </div>
        <p>
          <strong style={{ color: "#008575" }}>– – Actual</strong>　
          <strong style={{ color: "#2563eb" }}>━ Predicted</strong>
          {cap && snap.current.low !== null ? " · 90% band" : ""}
        </p>
        <Trend history={snap.history} reference={actual} />
        <p>
          Mean absolute error through this cycle · {fixed(mae)} cycles. Positive
          error means overestimation. Only the evaluation uses the known final
          cycle.
        </p>
      </section>
      <section className="sheet">
        <h2>Sensor diagnostics</h2>
        <div className="chips">
          {Object.entries(groups).map(([g, ids]) => (
            <button
              key={g}
              aria-pressed={ids.includes(n)}
              onClick={() => pick(ids[0])}
            >
              {g}
            </button>
          ))}
        </div>
        <div className="chips">
          {Object.values(groups)
            .find((ids) => ids.includes(n))!
            .map((s) => (
              <button key={s} aria-pressed={s === n} onClick={() => pick(s)}>
                S{s}
              </button>
            ))}
        </div>
        <h2>{names[n]}</h2>
        <p>
          {current == null
            ? "Unavailable"
            : fixed(current) + " standard deviations from baseline"}{" "}
          · {series.filter((v) => v === null).length} missing readings
        </p>
        <Signal values={series} name={"S" + n} />
        <p>
          Sensor groups help explore related signals. The model estimates life
          for the whole engine.
        </p>
      </section>
    </div>
  );
}

type Scenario = {
  original: number[];
  history: Snapshot["history"];
  missing: number;
  total: number;
};
export function Lab({
  query,
  unit,
  cycle,
  sensors,
}: {
  query: string;
  unit: number;
  cycle: number;
  sensors: number[];
}) {
  const [noise, setNoise] = useState(0),
    [loss, setLoss] = useState(0),
    [duration, setDuration] = useState(30),
    [off, setOff] = useState<number[]>([4]);
  const [result, setResult] = useState<Scenario>(),
    [error, setError] = useState(false);
  const url =
    "/api/scenario?" +
    query +
    "&unit=" +
    unit +
    "&cycle=" +
    cycle +
    "&noise=" +
    noise +
    "&loss=" +
    loss +
    "&duration=" +
    duration +
    off.map((n) => "&offline=" + n).join("");
  useEffect(() => {
    const controller = new AbortController();
    setResult(undefined);
    setError(false);
    const timer = setTimeout(
      () =>
        fetch(url, { signal: controller.signal })
          .then((r) => {
            if (!r.ok) throw Error();
            return r.json();
          })
          .then((data) => {
            if (!controller.signal.aborted) setResult(data);
          })
          .catch(() => {
            if (!controller.signal.aborted) setError(true);
          }),
      180,
    );
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [url]);
  const base = result?.original.at(-1),
    changed = result?.history.at(-1)?.[1];
  return (
    <div className="desk">
      <section className="sheet">
        <h2>Change sensor inputs</h2>
        <p>
          Start with the clean recording. Adjustments affect only the last{" "}
          {Math.min(duration, cycle)} cycles of this scenario.
        </p>
        <label className="dial">
          Noise · {noise} standard deviations
          <input
            type="range"
            min="0"
            max="1"
            step=".05"
            value={noise}
            onChange={(e) => setNoise(+e.target.value)}
          />
        </label>
        <label className="dial">
          Random loss · {loss}%
          <input
            type="range"
            min="0"
            max="100"
            value={loss}
            onChange={(e) => setLoss(+e.target.value)}
          />
        </label>
        <label className="dial">
          Duration · {Math.min(duration, cycle)} cycles
          <input
            type="range"
            min="1"
            max={cycle}
            value={Math.min(duration, cycle)}
            onChange={(e) => setDuration(+e.target.value)}
          />
        </label>
        <h2>Offline sensors</h2>
        <div className="chips">
          {sensors.map((n) => (
            <button
              title={names[n]}
              key={n}
              aria-pressed={off.includes(n)}
              onClick={() =>
                setOff(
                  off.includes(n) ? off.filter((x) => x !== n) : [...off, n],
                )
              }
            >
              S{n}
            </button>
          ))}
        </div>
        <button
          className="btn"
          onClick={() => {
            setNoise(0);
            setLoss(0);
            setOff([]);
            setDuration(30);
          }}
        >
          Reset to clean
        </button>
      </section>
      <section className="sheet" aria-live="polite">
        <h2>Prediction impact</h2>
        {result && base != null && changed != null ? (
          <>
            <div className="readout">
              <span>
                Original<b>{fixed(base)}</b>
              </span>
              <span>
                Simulated<b>{fixed(changed)}</b>
              </span>
              <span>
                Change<b>{signed(changed - base)}</b>
              </span>
            </div>
            <p>
              <strong style={{ color: "#008575" }}>– – Original</strong>　
              <strong style={{ color: "#2563eb" }}>━ Simulated</strong> · cycles
            </p>
            <Trend
              history={result.history}
              reference={result.original}
              title="Original"
            />
            <p>
              {result.missing} of {result.total} readings unavailable in the
              affected period. Faults can reduce reliability. Any interval shown
              uses clean-data calibration.
            </p>
          </>
        ) : (
          <p>
            {error
              ? "Unable to calculate this scenario. Adjust the controls to retry."
              : "Calculating…"}
          </p>
        )}
      </section>
    </div>
  );
}

import { useEffect, useRef, useState } from "react";
import { ArrowRight, ArrowUpRight, ArrowDownWideNarrow, ArrowUpNarrowWide, Pause, Play, Search, RotateCcw } from "lucide-react";
import type { Snapshot, Unit } from "./main";
import { Trend, Turbine } from "./visuals";
import "./overview.css";

const label = (n: number) => "ENG-" + String(n).padStart(3, "0");
const bands = ["Priority", "Watch", "Routine"];
const band = (v: number) => v <= 30 ? 0 : v <= 60 ? 1 : 2;
const colors = ["#da4758", "var(--highlight, #efaa32)", "#139570"];

type Props = {
  ranked: Unit[];
  cap: number | null;
  snap?: Snapshot;
  speed: number;
  playing: boolean;
  pending: boolean;
  cursor: number;
  fanSpeed: number | null;
  coreTemp: number | null;
  toggle: () => void;
  monitor: () => void;
  choose: (item: Unit) => void;
  seek: (cycle: number) => void;
};

function Ranking({ ranked, snap, choose }: Pick<Props, "ranked" | "snap" | "choose">) {
  const [query, search] = useState("");
  const [reverse, sort] = useState(false);
  const [all, expand] = useState(false);
  const counts = bands.map((_, i) => ranked.filter(e => band(e.median) === i).length);
  const matches = ranked.filter(e => label(e.unit).includes(query.trim().toUpperCase()));
  if (reverse) matches.reverse();
  const rows = all || query.trim() ? matches : matches.slice(0, 5);
  return (
    <section className="ranking sheet">
      <div className="ovTitle">
        <h2>Fleet ranking</h2>
        <button aria-label={reverse ? "Show shortest life first" : "Show longest life first"}
          title={reverse ? "Longest life first" : "Shortest life first"} onClick={() => sort(!reverse)}>
          {reverse ? <ArrowDownWideNarrow size={20}/> : <ArrowUpNarrowWide size={20}/>}
        </button>
      </div>
      <div className="distribution" aria-hidden="true">
        {counts.map((count, i) => {
          const share = 100 * count / ranked.length;
          return count > 0 && <span key={i} style={{width: share + "%", background: colors[i]}}>
            {share >= 14 && Math.round(share) + "%"}
          </span>;
        })}
      </div>
      <div className="bandKey">
        {bands.map((name, i) => <span key={name} title={["≤ 30 cycles", "Over 30 to 60 cycles", "Over 60 cycles"][i]}>
          <i style={{ background: colors[i] }}/>{counts[i]} {name}
        </span>)}
      </div>
      <label className="findEngine">
        <Search size={16}/>
        <input aria-label="Find engine" type="search" placeholder="Find engine" value={query}
          onChange={e => search(e.target.value)}/>
      </label>
      <div className="rankGrid rankLabels"><span>Engine</span><span>Cycle</span><span>Life left</span></div>
      <div className="rankRows">
        {rows.map(e => <button className="rankGrid" key={e.unit} onClick={() => choose(e)}
          aria-pressed={e.unit === snap?.current.unit}>
          <strong><i style={{ background: colors[band(e.median)] }}/>{label(e.unit)}
            <span className="sr-only"> {bands[band(e.median)]}</span>
          </strong>
          <span>{e.cycle}</span><span>{e.median.toFixed(2)} cycles</span>
        </button>)}
        {!rows.length && <p>No matching engines</p>}
      </div>
      {!query.trim() && <button className="expandRank" aria-expanded={all} onClick={() => expand(!all)}>
        {all ? "Show first 5" : "View all " + ranked.length + " engines"} <ArrowRight size={16}/>
      </button>}
      <div className="fleetMean">Average estimated life <b>{(ranked.reduce((sum, e) => sum + e.median, 0) / ranked.length).toFixed(2)} cycles</b></div>
    </section>
  );
}

export function Overview(props: Props) {
  const { ranked, snap, cap, playing, toggle, pending, seek, monitor } = props;
  const f = snap?.current;
  const detail = useRef<HTMLButtonElement>(null);
  const focusAfterSelection = useRef(false);
  useEffect(() => {
    if (!f || !focusAfterSelection.current) return;
    focusAfterSelection.current = false;
    detail.current?.focus({ preventScroll: true });
    detail.current?.scrollIntoView({ block: "center" });
  }, [f]);
  const unit = ranked.find(e => e.unit === f?.unit);
  const actual = snap && unit ? snap.history.map((_, i) => Math.min(cap ?? Infinity, unit.length - i - 1)) : [];
  const last = actual.at(-1) ?? 0;
  const error = (f?.median ?? 0) - last;
  const interval = f && f.low !== null && f.high !== null;
  const ended = f?.cycle === unit?.length;
  return (
    <div className="fleetDesk">
      <Ranking ranked={ranked} snap={snap} choose={item => {
        focusAfterSelection.current = window.matchMedia("(max-width: 1000px)").matches;
        props.choose(item);
      }}/>
      {f && snap && unit ? <>
        <section className="engineFocus">
          <Turbine playing={playing} speed={props.speed} fault={f.fault}
            fanSpeed={props.fanSpeed} coreTemp={props.coreTemp} status={bands[band(f.median)]}/>
          <div>
            <button ref={detail} onClick={monitor} title="Open fleet monitor" aria-label={"Open " + label(f.unit) + " in fleet monitor"}>
              {label(f.unit)} <ArrowUpRight size={20}/>
            </button>
            <strong data-review={bands[band(f.median)]}>{bands[band(f.median)]} review</strong>
            <div>Estimated remaining life</div>
            <div className="estimate"><b>{f.median.toFixed(2)}</b> cycles</div>
            <div className="estimateDetail">{interval
              ? "90% interval  " + f.low!.toFixed(2) + " – " + f.high!.toFixed(2) + " cycles"
              : cap ? "Capped at " + cap + " cycles" : "Full remaining life"}</div>
          </div>
        </section>
        <section className="sheet lifePlot">
          <div className="ovTitle"><h2>Actual vs predicted life</h2><span>Cycle <b>{f.cycle}</b> / {unit.length}</span></div>
          <div className="comparison">
            <span>Actual <b>{last}</b></span>
            <span>Predicted <b>{f.median.toFixed(2)}</b></span>
            <span>Error <b>{error > 0 ? "+" : ""}{error.toFixed(2)}</b></span>
          </div>
          <div className="plotNote">Remaining cycles · {cap ? "Actual capped at " + cap : "Full remaining life"}
            {f.fault !== 0 && <button onClick={monitor}> · Sensor simulation active ↗</button>}
          </div>
          <Trend history={snap.history} reference={actual}/>
          <div className="plotKey"><span>Actual</span><span>Predicted</span>{interval && <span>90% prediction interval</span>}</div>
          <div className="ovReplay">
            <button aria-label={ended ? "Restart at cycle one" : playing ? "Pause" : "Play"} disabled={pending}
              onClick={() => ended ? seek(1) : toggle()}>
              {ended ? <RotateCcw size={18}/> : playing ? <Pause size={18} fill="currentColor"/> : <Play size={18} fill="currentColor"/>}
            </button>
            <input aria-label="Observed cycle" type="range" min={1} max={unit.length}
              value={pending ? props.cursor : f.cycle} onChange={e => seek(+e.target.value)}/>
          </div>
        </section>
      </> : <div className="overviewLoading" role="status">Loading engine history…</div>}
    </div>
  );
}

import { createContext, useState, useContext, useEffect, useLayoutEffect, useRef } from "react";
import Plotly from "plotly.js-basic-dist-min";

export const DarkMode = createContext(false);

function usePlotColors() {
  const dark = useContext(DarkMode);
  return dark ? night : day;
}

const day = {
  text: "#59647a", grid: "#e8e3d9", zero: "#c9c2b7", actual: "#ae4808",
  prediction: "#185adb", band: "rgba(24,90,219,0.10)", edge: "rgba(24,90,219,0.32)",
  surface: "#fffcf6",
};
const night = {
  text: "#b4c1d4", grid: "#303e53", zero: "#53637b", actual: "#51d6be",
  prediction: "#83b4ff", band: "rgba(131,180,255,0.18)", edge: "rgba(131,180,255,0.45)",
  surface: "#161f2e",
};

export function Trend({
  history,
  reference,
  title = "Actual",
}: {
  history: (number | null)[][];
  reference?: number[];
  title?: string;
}) {
  const colors = usePlotColors();
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current!;
    const resize = new ResizeObserver(() => {
      if (el.clientWidth) Plotly.Plots.resize(el);
    });
    resize.observe(el);
    return () => {
      resize.disconnect();
      Plotly.purge(el);
    };
  }, []);
  useEffect(() => {
    const interval = history[0][0] !== null;
    const x = history.map((_, i) => i + 1);
    const trace = (
      col: number,
      name: string,
      color: string,
      width: number,
    ) => ({
      type: "scatter",
      mode: "lines",
      x,
      y: history.map((row) => row[col]),
      name,
      line: { color, width },
      hovertemplate: name + " %{y:.1f}<extra></extra>",
    });
    const axis = {
      fixedrange: true,
      zeroline: false,
      tickfont: {
        color: colors.text,
        size: 11,
        family: "IBM Plex Mono, ui-monospace, monospace",
      },
      gridcolor: colors.grid,
    };
    Plotly.react(
      ref.current,
      [
        ...(interval
          ? [
              trace(0, "Lower", colors.edge, 0.8),
              {
                ...trace(2, "Upper", colors.edge, 0.8),
                fill: "tonexty",
                fillcolor: colors.band,
              },
            ]
          : []),
        ...(reference
          ? [
              {
                ...trace(1, title, colors.actual, 2),
                y: reference,
                line: { color: colors.actual, width: 2, dash: "dash" },
              },
            ]
          : []),
        trace(1, interval ? "Median" : "Estimate", colors.prediction, 2.2),
        {
          x: [history.length],
          y: [history.at(-1)![1]],
          mode: "markers",
          marker: {
            size: 9,
            color: colors.prediction,
            line: { color: colors.surface, width: 2 },
          },
          hoverinfo: "skip",
        },
      ],
      {
        margin: { l: 36, t: 12, b: 40, r: 16 },
        autosize: true,
        showlegend: false,
        hovermode: "x unified",
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        font: { family: "IBM Plex Sans Variable, sans-serif", size: 11, color: colors.text },
        shapes: [
          {
            type: "line",
            xref: "paper",
            x0: 0,
            x1: 1,
            y0: 30,
            y1: 30,
            line: { color: "rgba(220, 38, 38, 0.25)", width: 1, dash: "dot" },
          },
          {
            type: "line",
            xref: "paper",
            x0: 0,
            x1: 1,
            y0: 60,
            y1: 60,
            line: { color: "rgba(217, 119, 6, 0.25)", width: 1, dash: "dot" },
          },
        ],
        xaxis: {
          ...axis,
          range: [0, Math.max(history.length + 2, 10)],
          showgrid: false,
          title: {
            text: "Observed cycle",
            font: { size: 11, color: colors.text },
            standoff: 8,
          },
        },
        yaxis: {
          ...axis,
          range: [
            0,
            Math.max(
              132,
              ...(reference ?? []).map((v) => v * 1.08),
              ...history.map((v) => (v[1] ?? 0) * 1.08),
            ),
          ],
          nticks: 7,
        },
      },
      { displayModeBar: false, responsive: true },
    );
  }, [history, reference, title, colors]);
  return (
    <div
      className="trend"
      ref={ref}
      role="img"
      aria-label={
        reference
          ? "Predicted cycles compared with " + title
          : "Estimated remaining cycles"
      }
    />
  );
}

type TurbineProps = {
  playing: boolean;
  speed: number;
  fanSpeed: number | null;
  coreTemp: number | null;
  fault: number;
  status: string;
};

const faultStation = (fault: number) => {
  if ([8, 13, 15].includes(fault)) return "fan";
  if ([2].includes(fault)) return "lpc";
  if ([3, 7, 11, 14].includes(fault)) return "hpc";
  if ([9, 12, 17].includes(fault)) return "core";
  if ([4, 20, 21].includes(fault)) return "lpt";
  return "";
};

type Engine = Awaited<ReturnType<typeof import("./engine").createEngine>>;

// Overview and Fleet Monitor are mutually exclusive. Move one live WebGL
// canvas between them and share any load already in progress.
let engine: Engine | undefined;
let loading: Promise<Engine> | undefined;
const motion = { angle: 0, velocity: 26 };

function loadEngine() {
  if (loading) return loading;
  const canvas = document.createElement("canvas");
  canvas.style.cssText = "display:block;width:100%;height:100%;filter:drop-shadow(0 4px 4px rgba(8,18,36,.32))";
  const controller = new AbortController();
  canvas.addEventListener("webglcontextlost", () => {
    controller.abort();
    if (engine?.canvas === canvas) engine = undefined;
  }, {once:true});
  loading = import("./engine")
    .then(module => module.createEngine(canvas, controller.signal))
    .then(instance => {
      if (controller.signal.aborted) throw Error("WebGL context lost");
      engine = instance;
      return instance;
    })
    .catch(error => {
      controller.abort();
      throw error;
    })
    .finally(() => { loading = undefined; });
  return loading;
}

export function Turbine({
  playing,
  speed,
  fanSpeed,
  coreTemp,
  fault,
  status,
}: TurbineProps) {
  const host = useRef<HTMLSpanElement>(null);
  const draw = useRef<Engine["draw"] | null>(null);
  const [failed, setFailed] = useState(false);
  const rotorRef = useRef<SVGGElement>(null);
  const flowRef = useRef<SVGGElement>(null);

  const flowOffsetRef = useRef(0);


  // Target angular velocity (deg/sec) driven by playback state & standardized S8 fan speed
  const s8Factor =
    fanSpeed !== null ? Math.max(0.75, Math.min(1.45, 1 + fanSpeed * 0.14)) : 1;
  // Compress visual speed at fast replay rates to limit backward blade aliasing.
  const targetVelocity =
    fault === 8 ? 14 : playing ? 145 * Math.sqrt(speed) * s8Factor : 28 * s8Factor;

  const targetRef = useRef(targetVelocity);
  targetRef.current = targetVelocity;

  useEffect(() => {
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = Math.max(0, Math.min(0.2, (now - last) / 1000));
      last = now;
      // Integrate the exponential response exactly. The rotor coasts down
      // more slowly than it accelerates, independent of the display refresh rate.
      const target = targetRef.current;
      const previous = motion.velocity;
      const tau = target > previous ? 0.52 : 0.85;
      const next = target + (previous - target) * Math.exp(-dt / tau);
      const travel = target * dt + (previous - next) * tau;
      motion.velocity = next;
      motion.angle = (motion.angle + travel) % 360;
      flowOffsetRef.current = (flowOffsetRef.current - travel * 0.28) % 36;

      draw.current?.(motion.angle, ...indicators.current, dt);
      if (rotorRef.current) {
        rotorRef.current.setAttribute(
          "transform",
          `rotate(${motion.angle.toFixed(2)})`,
        );
      }
      if (flowRef.current) {
        flowRef.current.setAttribute(
          "stroke-dashoffset",
          flowOffsetRef.current.toFixed(2),
        );
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  const station = faultStation(fault);
  const coreHeat =
    status === "Priority"
      ? "#e5484d"
      : status === "Watch"
        ? "#e5a93b"
        : "#3b82f6";
  const heatOpacity =
    coreTemp !== null
      ? Math.max(0.18, Math.min(0.55, 0.28 + coreTemp * 0.08))
      : 0.25;

  const indicators = useRef<[string, string, number]>([station, coreHeat, heatOpacity]);
  indicators.current = [station, coreHeat, heatOpacity];

  useLayoutEffect(() => {
    const element = host.current!;
    let disposed = false;
    let mounted: Engine | undefined;
    const fallback = () => {
      draw.current = null;
      mounted?.canvas.remove();
      setFailed(true);
    };
    const attach = (instance: Engine) => {
      if (disposed) return;
      mounted = instance;
      instance.attach(element);
      instance.canvas.addEventListener("webglcontextlost", fallback);
      instance.draw(motion.angle, ...indicators.current, 0);
      draw.current = instance.draw;
    };
    if (engine) attach(engine);
    else loadEngine().then(attach).catch(error => {
      if (!disposed) {
        console.warn("Using fallback engine", error);
        fallback();
      }
    });
    return () => {
      disposed = true;
      draw.current = null;
      mounted?.canvas.removeEventListener("webglcontextlost", fallback);
      mounted?.canvas.remove();
    };
  }, []);

  return (
    <span aria-hidden="true" className="turbine" style={{pointerEvents:"none"}}>
      <span ref={host} style={{display:"block",width:"100%",height:"100%"}} />
      {failed && <svg viewBox="0 0 460 230" style={{position:"absolute", inset:0,width:"100%",height:"100%"}}>

      <defs>
        <linearGradient id="casing" x2="0" y2="1">
          <stop stopColor="#94a3b8" />
          <stop offset=".16" stopColor="#475569" />
          <stop offset=".48" stopColor="#1e293b" />
          <stop offset=".85" stopColor="#0f172a" />
          <stop offset="1" stopColor="#64748b" />
        </linearGradient>
        <linearGradient id="blade" x2=".8" y2="1">
          <stop stopColor="#e2e8f0" />
          <stop offset=".45" stopColor="#64748b" />
          <stop offset=".92" stopColor="#1e293b" />
        </linearGradient>
        <linearGradient id="exhaust" x1="0" x2="1" y1="0" y2="0">
          <stop offset="0" stopColor={coreHeat} stopOpacity={heatOpacity} />
          <stop offset="1" stopColor={coreHeat} stopOpacity="0" />
        </linearGradient>
      </defs>

      {/* Subtle centerline & station markers */}
      <line
        x1="28"
        y1="115"
        x2="442"
        y2="115"
        stroke="rgba(238,240,245,0.10)"
        strokeWidth="1"
        strokeDasharray="4 4"
      />

      {/* Live airflow streamlines */}
      <g
        ref={flowRef}
        stroke={playing ? "rgba(147,197,253,0.42)" : "rgba(147,197,253,0.18)"}
        strokeWidth="1.2"
        strokeDasharray="10 26"
        fill="none"
      >
        <path d="M 18 72 L 105 72" />
        <path d="M 12 115 L 92 115" />
        <path d="M 18 158 L 105 158" />
        <path d="M 358 92 L 444 96" />
        <path d="M 358 138 L 444 134" />
      </g>

      <g
        transform="rotate(-7 220 115)"
        stroke="rgba(226,232,240,0.45)"
        strokeWidth=".75"
      >
        {/* Exhaust plume */}
        <path
          d="M352 90 L440 82 L440 148 L352 140 Z"
          fill="url(#exhaust)"
          stroke="none"
        />

        {/* Tailcone & exhaust nozzle */}
        <path fill="url(#casing)" d="M260 83L418 110V124L260 153Z" />
        <path
          fill="url(#casing)"
          d="M191 55L351 73Q374 114 351 159L191 185Z"
          stroke={station === "lpt" ? "#e5484d" : undefined}
          strokeWidth={station === "lpt" ? 1.6 : undefined}
        />

        {/* Turbine & compressor stage vanes */}
        {Array.from({ length: 24 }, (_, i) => (
          <path
            key={i}
            d={`M${225 + i * 5} ${58 + i * 0.62} q35 48 0 ${119 - i * 1.16}`}
            fill="none"
            stroke={
              station === "lpt" && i > 14
                ? "rgba(229,72,77,0.75)"
                : station === "core" && i >= 7 && i <= 14
                  ? "rgba(229,72,77,0.75)"
                  : "rgba(148,163,184,0.42)"
            }
          />
        ))}

        {/* Bypass nacelle & compressor housing */}
        <path
          d="M116 19Q182 13 277 42Q320 103 282 189Q207 207 116 211Z"
          fill="url(#casing)"
          stroke={
            station === "hpc" || station === "lpc" ? "#e5484d" : undefined
          }
          strokeWidth={station === "hpc" || station === "lpc" ? 1.6 : undefined}
        />
        {Array.from({ length: 12 }, (_, i) => (
          <path
            key={i}
            d={`M${139 + i * 12} ${19 + i * i * 0.15} Q${239 + i * 9} 102 ${141 + i * 12} ${210 - i * i * 0.15}`}
            fill="none"
            opacity={i % 4 === 0 ? 0.65 : 0.2}
          />
        ))}
        <path d="M157 52L276 64M184 155L290 146M164 177L286 165" fill="none" />

        {/* Intake lip & fan shroud */}
        <ellipse
          cx="115"
          cy="115"
          rx="77"
          ry="96"
          fill="url(#casing)"
          stroke={station === "fan" ? "#e5484d" : undefined}
          strokeWidth={station === "fan" ? 1.8 : undefined}
        />
        <ellipse cx="112" cy="115" rx="67" ry="86" fill="#090d16" />

        {/* Rotating 26-blade N1 fan & spinner */}
        <g transform="translate(112 115) scale(.76 1)">
          <g ref={rotorRef}>
            {Array.from({ length: 26 }, (_, i) => (
              <path
                key={i}
                transform={`rotate(${(360 * i) / 26})`}
                fill="url(#blade)"
                stroke="rgba(226,232,240,0.4)"
                strokeWidth=".45"
                d="M-6 -14 Q-28 -39 -18 -81 L-1 -84 Q-9 -45 6 -16Z"
              />
            ))}
            <circle r="21" fill="url(#casing)" />
            <path
              d="M-1 -19Q-56 -3 -14 17Q8 22 14 2Q14 -20 -1 -19"
              fill="url(#blade)"
            />
          </g>
        </g>
      </g>

      </svg>}
    </span>
  );
}

export function Signal({
  values,
  name,
}: {
  values: (number | null)[];
  name: string;
}) {
  const colors = usePlotColors();
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current!;
    const resize = new ResizeObserver(() => {
      if (el.clientWidth) Plotly.Plots.resize(el);
    });
    resize.observe(el);
    return () => {
      resize.disconnect();
      Plotly.purge(el);
    };
  }, []);
  useEffect(() => {
    const present = values.some((v) => v !== null);
    Plotly.react(
      ref.current,
      [
        {
          x: values.map((_, i) => i + 1),
          y: values,
          mode: "lines+markers",
          line: { color: colors.prediction, width: 1.6 },
          marker: { size: 3 },
          connectgaps: false,
          hovertemplate: name + " · cycle %{x}<br>%{y:.2f} SD<extra></extra>",
        },
      ],
      {
        autosize: true,
        margin: { l: 42, t: 12, b: 40, r: 16 },
        showlegend: false,
        annotations: present
          ? []
          : [
              {
                text: "No readings available",
                showarrow: false,
                xref: "paper",
                yref: "paper",
                x: 0.5,
                y: 0.5,
              },
            ],
        xaxis: {
          range: [0, Math.max(10, values.length + 1)],
          title: { text: "Observed cycle", standoff: 7 },
          showgrid: false,
        },
        yaxis: { gridcolor: colors.grid, zerolinecolor: colors.zero },
        font: { family: "IBM Plex Sans Variable", size: 11, color: colors.text },
      },
      { displayModeBar: false, responsive: true },
    );
  }, [values, name, colors]);
  return (
    <div
      ref={ref}
      className="trend"
      role="img"
      aria-label={name + " standardized sensor history"}
    />
  );
}

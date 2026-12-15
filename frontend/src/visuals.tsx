import { useEffect, useRef } from "react";
import Plotly from "plotly.js-basic-dist-min";

export function Trend({ history }: { history: number[][] }) {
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
      tickfont: { color: "#65758c", size: 11 },
      gridcolor: "#e8edf4",
    };
    Plotly.react(
      ref.current,
      [
        trace(0, "Lower", "#a0bff6", 0.6),
        {
          ...trace(2, "Upper", "#a0bff6", 0.6),
          fill: "tonexty",
          fillcolor: "rgba(47,115,244,.15)",
        },
        trace(1, "Median", "#2264da", 2.5),
        {
          x: [history.length],
          y: [history.at(-1)![1]],
          mode: "markers",
          marker: {
            size: 10,
            color: "#2264da",
            line: { color: "white", width: 2 },
          },
          hoverinfo: "skip",
        },
      ],
      {
        margin: { l: 35, t: 10, b: 40, r: 19 },
        autosize: true,
        showlegend: false,
        hovermode: "x unified",
        font: { family: "Inter Variable,Arial", size: 11 },
        xaxis: {
          ...axis,
          range: [0, Math.max(history.length + 2, 10)],
          showgrid: false,
          title: {
            text: "Observed cycle",
            font: { size: 11, color: "#64748b" },
            standoff: 5,
          },
        },
        yaxis: { ...axis, range: [0, 131], dtick: 25 },
      },
      { displayModeBar: false, responsive: true },
    );
  }, [history]);
  return (
    <div
      className="trend"
      ref={ref}
      role="img"
      aria-label="Predicted remaining cycles and interval over time"
    />
  );
}

export function Turbine() {
  return (
    <svg viewBox="0 0 440 230" aria-hidden="true" className="turbine">
      <defs>
        <linearGradient id="metal" x2="0" y2="1">
          <stop stopColor="#a7d4fc" />
          <stop offset=".18" stopColor="#4879a7" />
          <stop offset=".45" stopColor="#214e79" />
          <stop offset=".84" stopColor="#092744" />
          <stop offset="1" stopColor="#6395c4" />
        </linearGradient>
        <linearGradient id="blade" x2=".8" y2="1">
          <stop stopColor="#ccedff" />
          <stop offset=".46" stopColor="#568dbd" />
          <stop offset=".9" stopColor="#163551" />
        </linearGradient>
        <pattern id="mesh" width="22" height="22" patternUnits="userSpaceOnUse">
          <path d="M0 22V0H22" fill="none" stroke="#80b6fc" opacity=".24" />
        </pattern>
      </defs>
      <rect width="440" height="230" fill="url(#mesh)" />
      <g transform="rotate(-9 220 115)" stroke="#9dcef8" strokeWidth=".8">
        <path fill="url(#metal)" d="M260 83L418 110V124L260 153Z" />
        <path fill="url(#metal)" d="M191 55L351 73Q374 114 351 159L191 185Z" />
        {Array.from({ length: 24 }, (_, i) => (
          <path
            key={i}
            d={`M${225 + i * 5} ${58 + i * 0.62} q35 48 0 ${119 - i * 1.16}`}
            fill="none"
            stroke="#74a8da"
            opacity=".7"
          />
        ))}
        <path
          d="M116 19Q182 13 277 42Q320 103 282 189Q207 207 116 211Z"
          fill="url(#metal)"
        />
        {Array.from({ length: 12 }, (_, i) => (
          <path
            key={i}
            d={`M${139 + i * 12} ${19 + i * i * 0.15} Q${239 + i * 9} 102 ${141 + i * 12} ${210 - i * i * 0.15}`}
            fill="none"
            opacity={i % 4 === 0 ? 0.86 : 0.23}
          />
        ))}
        <path d="M157 52L276 64M184 155L290 146M164 177L286 165" fill="none" />
        <ellipse cx="115" cy="115" rx="77" ry="96" fill="url(#metal)" />
        <ellipse cx="112" cy="115" rx="67" ry="86" fill="#081e38" />
        <g transform="translate(112 115) scale(.76 1)">
          {Array.from({ length: 26 }, (_, i) => (
            <path
              key={i}
              transform={`rotate(${(360 * i) / 26})`}
              fill="url(#blade)"
              strokeWidth=".45"
              d="M-6 -14 Q-28 -39 -18 -81 L-1 -84 Q-9 -45 6 -16Z"
            />
          ))}
          <circle r="21" fill="url(#metal)" />
          <path
            d="M-1 -19Q-56 -3 -14 17Q8 22 14 2Q14 -20 -1 -19"
            fill="url(#blade)"
          />
        </g>
      </g>
    </svg>
  );
}

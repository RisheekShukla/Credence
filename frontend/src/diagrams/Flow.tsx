// Minimal SVG flow diagrams: rounded nodes and curved connectors, no library.
import { useId } from "react";

export type NodeTone = "ink" | "accent" | "good" | "violet" | "warn" | "plain" | "muted";
export interface FlowNode { id: string; x: number; y: number; w?: number; h?: number; title: string; sub?: string; tone?: NodeTone; tag?: string }
export interface FlowEdge { from: string; to: string; label?: string; dashed?: boolean; side?: "h" | "v"; /** Return path drawn under both nodes. */ below?: boolean }
export interface FlowGroup { x: number; y: number; w: number; h: number; label: string }

const TONES: Record<NodeTone, { fill: string; stroke: string; title: string; sub: string; tag: string }> = {
  ink: { fill: "#0e1b36", stroke: "#0e1b36", title: "#ffffff", sub: "#aab4cc", tag: "#6fd3c5" },
  accent: { fill: "#e3f2ef", stroke: "#b9dcd6", title: "#0a4a44", sub: "#3f7a73", tag: "#0d6e66" },
  good: { fill: "#e8f4ec", stroke: "#bfe0cb", title: "#14532d", sub: "#3f7d5a", tag: "#1f7a44" },
  violet: { fill: "#efecf8", stroke: "#d3cdea", title: "#3d3176", sub: "#6a5fa6", tag: "#5a4a9c" },
  warn: { fill: "#fbf1dd", stroke: "#ecd6a8", title: "#6f4104", sub: "#93681f", tag: "#9a5b06" },
  plain: { fill: "#ffffff", stroke: "#d9d4ca", title: "#0e1b36", sub: "#677086", tag: "#677086" },
  muted: { fill: "#f4f2ed", stroke: "#e6e2da", title: "#3b4660", sub: "#677086", tag: "#677086" },
};

const W = 170;
const H = 64;

export function Flow({ width, height, nodes, edges, groups = [], title }: { width: number; height: number; nodes: FlowNode[]; edges: FlowEdge[]; groups?: FlowGroup[]; title: string }) {
  const marker = useId().replace(/:/g, "");
  const byId = new Map(nodes.map((n) => [n.id, { ...n, w: n.w ?? W, h: n.h ?? H }]));
  return (
    <svg className="diagram" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={title} style={{ minWidth: Math.min(width, 640) }}>
      <defs>
        <marker id={marker} viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M1 1l8 4-8 4" fill="none" stroke="#8b93a5" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        </marker>
      </defs>
      {groups.map((g) => (
        <g key={g.label}>
          <rect x={g.x} y={g.y} width={g.w} height={g.h} rx={16} fill="#fcfbf9" stroke="#e6e2da" />
          <text x={g.x + 16} y={g.y + 22} fontSize="11" fontWeight="600" letterSpacing="0.08em" fill="#677086">{g.label.toUpperCase()}</text>
        </g>
      ))}
      {edges.map((e, i) => {
        const a = byId.get(e.from), b = byId.get(e.to);
        if (!a || !b) return null;
        const vertical = e.side ? e.side === "v" : Math.abs((b.y + b.h / 2) - (a.y + a.h / 2)) > Math.abs((b.x + b.w / 2) - (a.x + a.w / 2));
        let d: string, lx: number, ly: number;
        if (e.below) {
          const x1 = a.x + a.w / 2, x2 = b.x + b.w / 2, y = Math.max(a.y + a.h, b.y + b.h), dip = y + 44;
          d = `M${x1},${a.y + a.h} C${x1},${dip} ${x2},${dip} ${x2},${b.y + b.h + 2}`;
          lx = (x1 + x2) / 2; ly = dip + 10;
          return (
            <g key={i}>
              <path d={d} fill="none" stroke="#8b93a5" strokeWidth="1.6" strokeDasharray="5 5" markerEnd={`url(#${marker})`} />
              {e.label && <text x={lx} y={ly} fontSize="11.5" fill="#3b4660" fontWeight="600" textAnchor="middle">{e.label}</text>}
            </g>
          );
        }
        if (vertical) {
          const down = b.y > a.y;
          const x1 = a.x + a.w / 2, y1 = down ? a.y + a.h : a.y, x2 = b.x + b.w / 2, y2 = down ? b.y - 2 : b.y + b.h + 2;
          const my = (y1 + y2) / 2;
          d = `M${x1},${y1} C${x1},${my} ${x2},${my} ${x2},${y2}`;
          lx = (x1 + x2) / 2 + 8; ly = my;
        } else {
          const right = b.x > a.x;
          const x1 = right ? a.x + a.w : a.x, y1 = a.y + a.h / 2, x2 = right ? b.x - 2 : b.x + b.w + 2, y2 = b.y + b.h / 2;
          const mx = (x1 + x2) / 2;
          d = `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`;
          lx = mx; ly = (y1 + y2) / 2 - 8;
        }
        return (
          <g key={i}>
            <path d={d} fill="none" stroke="#b3b9c6" strokeWidth="1.6" strokeDasharray={e.dashed ? "5 5" : undefined} markerEnd={`url(#${marker})`} />
            {e.label && <text x={lx} y={ly} fontSize="11.5" fontWeight="550" fill="#3b4660" textAnchor={vertical ? "start" : "middle"} paintOrder="stroke" stroke="#ffffff" strokeWidth="4" strokeLinejoin="round">{e.label}</text>}
          </g>
        );
      })}
      {[...byId.values()].map((n) => {
        const t = TONES[n.tone || "plain"];
        const titleY = n.sub ? n.y + n.h / 2 - 3 : n.y + n.h / 2 + 5;
        return (
          <g key={n.id}>
            <rect x={n.x} y={n.y} width={n.w} height={n.h} rx={10} fill={t.fill} stroke={t.stroke} />
            {n.tag && <text x={n.x + 14} y={n.y + 18} fontSize="10" fontWeight="650" letterSpacing="0.08em" fill={t.tag}>{n.tag.toUpperCase()}</text>}
            <text x={n.x + 14} y={n.tag ? titleY + 6 : titleY} fontSize="13.5" fontWeight="620" fill={t.title}>{n.title}</text>
            {n.sub && <text x={n.x + 14} y={(n.tag ? titleY + 6 : titleY) + 18} fontSize="11.5" fill={t.sub}>{n.sub}</text>}
          </g>
        );
      })}
    </svg>
  );
}

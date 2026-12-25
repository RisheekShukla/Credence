// Minimal SVG flow diagrams: rounded nodes and curved connectors, no library.
import { useId } from "react";

export type NodeTone = "ink" | "accent" | "good" | "violet" | "warn" | "plain" | "muted";
export interface FlowNode { id: string; x: number; y: number; w?: number; h?: number; title: string; sub?: string; tone?: NodeTone; tag?: string }
export interface FlowEdge { from: string; to: string; label?: string; dashed?: boolean; side?: "h" | "v"; /** Return path drawn under both nodes. */ below?: boolean }
export interface FlowGroup { x: number; y: number; w: number; h: number; label: string }

const TONES: Record<NodeTone, { fill: string; stroke: string; title: string; sub: string; tag: string }> = {
  ink: { fill: "#0b1220", stroke: "#0b1220", title: "#ffffff", sub: "#94a3b8", tag: "#7c9cff" },
  accent: { fill: "#edf1ff", stroke: "#c9d3f7", title: "#1e2f7a", sub: "#4a5b9c", tag: "#3b5bdb" },
  good: { fill: "#e9f7f1", stroke: "#b7e4d2", title: "#064e3b", sub: "#3f7d68", tag: "#047857" },
  violet: { fill: "#f3f0ff", stroke: "#d8cff9", title: "#3b2a85", sub: "#6b5ab0", tag: "#6741d9" },
  warn: { fill: "#fdf5e6", stroke: "#f3d7a8", title: "#7a4605", sub: "#9a6a2a", tag: "#a15c07" },
  plain: { fill: "#ffffff", stroke: "#e2e8f0", title: "#0b1220", sub: "#64748b", tag: "#3b5bdb" },
  muted: { fill: "#f7f8fa", stroke: "#e2e8f0", title: "#334155", sub: "#64748b", tag: "#64748b" },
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
          <path d="M1 1l8 4-8 4" fill="none" stroke="#94a3b8" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        </marker>
      </defs>
      {groups.map((g) => (
        <g key={g.label}>
          <rect x={g.x} y={g.y} width={g.w} height={g.h} rx={16} fill="#fbfcfd" stroke="#e2e8f0" strokeDasharray="4 4" />
          <text x={g.x + 16} y={g.y + 22} fontSize="11" fontWeight="600" letterSpacing="0.08em" fill="#94a3b8">{g.label.toUpperCase()}</text>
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
              <path d={d} fill="none" stroke="#a5b4fc" strokeWidth="1.6" strokeDasharray="5 5" markerEnd={`url(#${marker})`} />
              {e.label && <text x={lx} y={ly} fontSize="11.5" fill="#4f5fc4" fontWeight="600" textAnchor="middle">{e.label}</text>}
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
            <path d={d} fill="none" stroke="#cbd5e1" strokeWidth="1.6" strokeDasharray={e.dashed ? "5 5" : undefined} markerEnd={`url(#${marker})`} />
            {e.label && <text x={lx} y={ly} fontSize="11" fill="#64748b" textAnchor={vertical ? "start" : "middle"}>{e.label}</text>}
          </g>
        );
      })}
      {[...byId.values()].map((n) => {
        const t = TONES[n.tone || "plain"];
        const titleY = n.sub ? n.y + n.h / 2 - 3 : n.y + n.h / 2 + 5;
        return (
          <g key={n.id}>
            <rect x={n.x} y={n.y} width={n.w} height={n.h} rx={12} fill={t.fill} stroke={t.stroke} />
            {n.tag && <text x={n.x + 14} y={n.y + 18} fontSize="10" fontWeight="650" letterSpacing="0.08em" fill={t.tag}>{n.tag.toUpperCase()}</text>}
            <text x={n.x + 14} y={n.tag ? titleY + 6 : titleY} fontSize="13.5" fontWeight="620" fill={t.title}>{n.title}</text>
            {n.sub && <text x={n.x + 14} y={(n.tag ? titleY + 6 : titleY) + 18} fontSize="11.5" fill={t.sub}>{n.sub}</text>}
          </g>
        );
      })}
    </svg>
  );
}

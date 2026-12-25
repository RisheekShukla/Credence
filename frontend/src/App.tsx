import { useEffect, useState } from "react";
import { Link, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { getStatus } from "./api/endpoints";
import type { ServiceStatus } from "./api/types";
import { ErrorBoundary, Icon, Logo } from "./ui/components";
import Landing from "./pages/Landing";
import Demo from "./pages/Demo";
import Architecture from "./pages/Architecture";

type Service = { state: "checking" } | { state: "up"; status: ServiceStatus } | { state: "down" };

function useService(): Service {
  const [service, setService] = useState<Service>({ state: "checking" });
  useEffect(() => {
    let live = true;
    getStatus().then((status) => live && setService({ state: "up", status }), () => live && setService({ state: "down" }));
    return () => { live = false; };
  }, []);
  return service;
}

function ServiceDot({ service }: { service: Service }) {
  if (service.state === "checking") return <span className="service-dot"><i /><span>Connecting…</span></span>;
  if (service.state === "down") return <span className="service-dot down" title="The Credence API on 127.0.0.1:8016 did not answer"><i /><span>Service offline</span></span>;
  const s = service.status;
  return (
    <span className="service-dot up" title={`OCR ${s.ocr.available ? "on" : "off"}`}>
      <i /><span>{s.llm_configured ? `Live · ${s.llm_model}` : "Live · LLM not configured"}</span>
    </span>
  );
}

export default function App() {
  const service = useService();
  const { pathname } = useLocation();
  useEffect(() => { window.scrollTo(0, 0); }, [pathname]);
  return (
    <>
      <header className="site-header">
        <div className="container">
          <Link to="/" className="brand"><Logo size={26} /> Credence</Link>
          <nav className="nav">
            <NavLink to="/" end>Overview</NavLink>
            <NavLink to="/demo">Workspace</NavLink>
            <NavLink to="/architecture">Architecture</NavLink>
          </nav>
          <ServiceDot service={service} />
        </div>
      </header>
      <main>
        <ErrorBoundary key={pathname} label="This page">
        <Routes>
          <Route path="/" element={<Landing />} />
          <Route path="/demo" element={<Demo service={service.state === "up" ? service.status : null} offline={service.state === "down"} />} />
          <Route path="/architecture" element={<Architecture />} />
          <Route path="*" element={<div className="container page-hero"><h1>Not found</h1><p><Link to="/">Back to the overview</Link></p></div>} />
        </Routes>
        </ErrorBoundary>
      </main>
      <footer className="site-footer">
        <div className="container">
          <span>Credence is an engineering project that runs on fictional lending policies and synthetic documents. It prepares evidence for a human reviewer and never approves or rejects a loan.</span>
          <span className="row">
            <a href="/playground/static/workbench/index.html" target="_blank" rel="noreferrer">Developer workbench <Icon name="external" size={13} /></a>
            <a href="/docs" target="_blank" rel="noreferrer">API reference <Icon name="external" size={13} /></a>
          </span>
        </div>
      </footer>
    </>
  );
}

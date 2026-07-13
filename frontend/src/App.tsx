import { useEffect, useState } from "react";
import { Link, Navigate, Route, Routes, useLocation, useSearchParams } from "react-router-dom";
import { Athlete, api } from "./api/client";
import { AdminSync } from "./pages/AdminSync";
import { Dashboard } from "./pages/Dashboard";
import { GenerateTitle } from "./pages/GenerateTitle";
import { Login } from "./pages/Login";

function AppHeader({ athlete }: { athlete: Athlete | null }) {
  const location = useLocation();
  const isActive = (path: string) => location.pathname === path || location.pathname.startsWith(path + "/");

  return (
    <header>
      <div className="logo">
        <div className="logo-icon">🚴</div>
        <div>
          <h1>Strava Titel Generator</h1>
          <p className="subtitle">Im Stil von Malte Dietz</p>
        </div>
      </div>
      {athlete && (
        <nav className="tabs">
          <Link to="/" className={isActive("/") && location.pathname === "/" ? "active" : ""}>
            Rides
          </Link>
          <Link to="/admin" className={isActive("/admin") ? "active" : ""}>
            Admin
          </Link>
          <span style={{ color: "var(--muted)", fontSize: "0.85rem", alignSelf: "center" }}>
            {athlete.display_name}
          </span>
        </nav>
      )}
    </header>
  );
}

export default function App() {
  const [athlete, setAthlete] = useState<Athlete | null>(null);
  const [loading, setLoading] = useState(true);
  const [searchParams, setSearchParams] = useSearchParams();
  const athleteIdParam = searchParams.get("athlete_id");
  const athleteId = athleteIdParam ? Number(athleteIdParam) : athlete?.id;

  useEffect(() => {
    if (searchParams.get("connected")) {
      searchParams.delete("connected");
      searchParams.delete("training");
      setSearchParams(searchParams, { replace: true });
    }
  }, [searchParams, setSearchParams]);

  useEffect(() => {
    api
      .me()
      .then(setAthlete)
      .catch(() => setAthlete(null))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="container">
        <div className="card">Lade…</div>
      </div>
    );
  }

  return (
    <div className="container">
      <AppHeader athlete={athlete} />
      {!athlete ? (
        <Login />
      ) : (
        <Routes>
          <Route path="/" element={<Dashboard athleteId={athleteId} />} />
          <Route path="/generate/:id" element={<GenerateTitle athleteId={athleteId} />} />
          <Route path="/admin" element={<AdminSync />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      )}
    </div>
  );
}

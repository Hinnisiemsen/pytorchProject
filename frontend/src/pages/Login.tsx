import { api } from "../api/client";

export function Login() {
  return (
    <div className="card" style={{ textAlign: "center", padding: "3rem 2rem" }}>
      <h2 style={{ marginTop: 0 }}>Mit Strava verbinden</h2>
      <p style={{ color: "var(--muted)", maxWidth: 420, margin: "0 auto 2rem" }}>
        Verbinde dein Strava-Konto, um Rides zu laden und Titel im Stil von Malte Dietz
        generieren zu lassen.
      </p>
      <div style={{ display: "flex", gap: "0.75rem", justifyContent: "center", flexWrap: "wrap" }}>
        <a href={api.stravaLoginUrl(false)}>
          <button type="button" className="btn-primary">
            Strava verbinden
          </button>
        </a>
        <a href={api.stravaLoginUrl(true)}>
          <button type="button" className="btn-secondary">
            Als Trainings-Account (Malte)
          </button>
        </a>
      </div>
    </div>
  );
}

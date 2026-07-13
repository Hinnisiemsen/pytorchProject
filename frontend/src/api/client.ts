const API_BASE = import.meta.env.VITE_API_URL || "/api";

export interface Athlete {
  id: number;
  strava_id: number;
  display_name: string;
  is_training_account: boolean;
}

export interface Activity {
  id: number;
  strava_id: number;
  name: string;
  sport_type: string | null;
  activity_type: string | null;
  distance: number | null;
  moving_time: number | null;
  total_elevation_gain: number | null;
  average_speed: number | null;
  start_date_local: string | null;
  trainer: boolean;
  commute: boolean;
  region: string | null;
}

export interface AdminStatus {
  training_account: Athlete | null;
  activity_count: number;
  ride_count: number;
  model_path: string;
  model_loaded: boolean;
  latest_dataset: string | null;
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options?.headers || {}) },
    ...options,
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || response.statusText);
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return response.json();
}

export const api = {
  health: () => request<{ status: string; model_loaded: boolean; training_activities: number }>("/health"),
  me: () => request<Athlete | null>("/auth/me"),
  activities: (athleteId?: number) =>
    request<Activity[]>(`/activities${athleteId ? `?athlete_id=${athleteId}` : ""}`),
  generateTitle: (activityId: number, numSuggestions = 3) =>
    request<{ suggestions: string[]; prompt: string }>(`/activities/${activityId}/generate-title`, {
      method: "POST",
      body: JSON.stringify({ num_suggestions: numSuggestions }),
    }),
  updateTitle: (activityId: number, title: string, athleteId?: number) =>
    request<Activity>(`/activities/${activityId}/title${athleteId ? `?athlete_id=${athleteId}` : ""}`, {
      method: "PUT",
      body: JSON.stringify({ title }),
    }),
  adminStatus: () => request<AdminStatus>("/admin/status"),
  syncTraining: () => request<{ synced: number; skipped_non_rides: number; pages: number }>("/admin/sync/training", { method: "POST" }),
  exportDataset: () => request<{ dataset_path: string }>("/admin/export-dataset", { method: "POST" }),
  stravaLoginUrl: (training = false) => `${API_BASE}/auth/strava${training ? "?training=true" : ""}`,
};

export function formatDistance(meters: number | null): string {
  if (!meters) return "–";
  return `${(meters / 1000).toFixed(1)} km`;
}

export function formatDuration(seconds: number | null): string {
  if (!seconds) return "–";
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  return h > 0 ? `${h}h ${m}m` : `${m}m`;
}

export function formatDate(value: string | null): string {
  if (!value) return "–";
  return new Date(value).toLocaleDateString("de-DE", {
    weekday: "short",
    day: "2-digit",
    month: "short",
    year: "numeric",
  });
}

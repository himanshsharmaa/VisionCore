"""
Zero-Install Local Storage (SQLite + JSON), Base64 HTML Evidence Report Generator,
and Offline-Safe Hybrid RAG Copilot for VisionCore Portable Viva Mode.

Zero MongoDB, Qdrant, Sentence-Transformers, or PyTorch dependencies.
"""

from __future__ import annotations

import base64
import contextlib
import html
import json
import math
import re
import sqlite3
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

EventType = Literal["NEAR_MISS", "ACCIDENT"]
SeverityLevel = Literal["MEDIUM", "HIGH", "CRITICAL"]
LightingLevel = Literal["day", "dusk", "night"]


class VivaIncident(BaseModel):
    """Portable incident record persisted to SQLite and JSON."""

    event_id: str
    video_name: str
    event_type: EventType
    severity: SeverityLevel
    video_timestamp_sec: float
    involved_objects: list[str] = Field(default_factory=list)
    min_ttc_sec: float | None = None
    overlap_iou: float = 0.0
    speed_drop_pct: float = 0.0
    risk_score: int = Field(ge=0, le=100)
    lighting: LightingLevel = "day"
    summary_text: str
    screenshots: dict[str, str] = Field(default_factory=lambda: {"pre": "", "peak": "", "post": ""})
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    # Additive speed & fault attribution fields (safe defaults for existing records)
    involved_speeds_kmh: dict[str, float] = Field(default_factory=dict)
    max_impact_speed_kmh: float = 0.0
    faulty_party: str = ""
    affected_party: str = ""
    fault_confidence: str = ""
    fault_score: int = 0
    fault_reason: str = ""
    fault_disclaimer: str = (
        "Preliminary computer-vision heuristic estimate based on monocular trajectory & speed."
    )


class RAGCopilotResponse(BaseModel):
    """Grounded Safety Copilot response with strict citation verification."""

    query: str
    answer: str
    cited_event_ids: list[str] = Field(default_factory=list)
    cited_incidents: list[VivaIncident] = Field(default_factory=list)
    abstained: bool = False
    parsed_filters: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0
    mode: str = "offline_bm25_hybrid"


class VivaIncidentStore:
    """
    Thread-safe SQLite + JSON store for VisionCore Portable Viva incidents.
    Default paths: artifacts/viva_incidents.db and artifacts/viva_incidents.json.
    """

    def __init__(
        self,
        db_path: str | Path = "artifacts/viva_incidents.db",
        json_path: str | Path = "artifacts/viva_incidents.json",
    ) -> None:
        self.db_path = Path(db_path)
        self.json_path = Path(json_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    event_id TEXT PRIMARY KEY,
                    video_name TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    video_timestamp_sec REAL NOT NULL,
                    involved_objects_json TEXT NOT NULL,
                    min_ttc_sec REAL,
                    overlap_iou REAL NOT NULL,
                    speed_drop_pct REAL NOT NULL,
                    risk_score INTEGER NOT NULL,
                    lighting TEXT NOT NULL,
                    summary_text TEXT NOT NULL,
                    screenshots_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    max_impact_speed_kmh REAL DEFAULT 0.0,
                    involved_speeds_json TEXT DEFAULT '{}',
                    faulty_party TEXT DEFAULT '',
                    affected_party TEXT DEFAULT '',
                    fault_confidence TEXT DEFAULT '',
                    fault_score INTEGER DEFAULT 0,
                    fault_reason TEXT DEFAULT '',
                    fault_disclaimer TEXT DEFAULT 'Preliminary computer-vision heuristic estimate based on monocular trajectory & speed.'
                )
                """
            )
            # Idempotent migration for existing databases created prior to v1.2 telemetry schema
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(incidents)").fetchall()
            }
            migrations = {
                "max_impact_speed_kmh": "REAL DEFAULT 0.0",
                "involved_speeds_json": "TEXT DEFAULT '{}'",
                "faulty_party": "TEXT DEFAULT ''",
                "affected_party": "TEXT DEFAULT ''",
                "fault_confidence": "TEXT DEFAULT ''",
                "fault_score": "INTEGER DEFAULT 0",
                "fault_reason": "TEXT DEFAULT ''",
                "fault_disclaimer": (
                    "TEXT DEFAULT 'Preliminary computer-vision heuristic estimate based on monocular trajectory & speed.'"
                ),
            }
            for col_name, col_def in migrations.items():
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE incidents ADD COLUMN {col_name} {col_def}")
            conn.commit()

    @staticmethod
    def _row_to_incident(row: sqlite3.Row) -> VivaIncident:
        keys = set(row.keys())
        raw_speeds = row["involved_speeds_json"] if "involved_speeds_json" in keys else "{}"
        try:
            speeds_map = json.loads(raw_speeds or "{}")
        except Exception:
            speeds_map = {}

        return VivaIncident(
            event_id=row["event_id"],
            video_name=row["video_name"],
            event_type=row["event_type"],
            severity=row["severity"],
            video_timestamp_sec=float(row["video_timestamp_sec"]),
            involved_objects=json.loads(row["involved_objects_json"]),
            min_ttc_sec=(None if row["min_ttc_sec"] is None else float(row["min_ttc_sec"])),
            overlap_iou=float(row["overlap_iou"]),
            speed_drop_pct=float(row["speed_drop_pct"]),
            risk_score=int(row["risk_score"]),
            lighting=row["lighting"],
            summary_text=row["summary_text"],
            screenshots=json.loads(row["screenshots_json"]),
            created_at=row["created_at"],
            involved_speeds_kmh={str(k): float(v) for k, v in speeds_map.items()},
            max_impact_speed_kmh=float(row["max_impact_speed_kmh"] or 0.0)
            if "max_impact_speed_kmh" in keys
            else 0.0,
            faulty_party=(row["faulty_party"] or "") if "faulty_party" in keys else "",
            affected_party=(row["affected_party"] or "") if "affected_party" in keys else "",
            fault_confidence=(row["fault_confidence"] or "") if "fault_confidence" in keys else "",
            fault_score=int(row["fault_score"] or 0) if "fault_score" in keys else 0,
            fault_reason=(row["fault_reason"] or "") if "fault_reason" in keys else "",
            fault_disclaimer=(
                row["fault_disclaimer"]
                or "Preliminary computer-vision heuristic estimate based on monocular trajectory & speed."
            )
            if "fault_disclaimer" in keys
            else "Preliminary computer-vision heuristic estimate based on monocular trajectory & speed.",
        )

    def _sync_json_unlocked(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            "SELECT * FROM incidents ORDER BY created_at DESC, video_timestamp_sec DESC"
        ).fetchall()
        payload = [self._row_to_incident(r).model_dump(mode="json") for r in rows]
        self.json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def upsert_incident(self, incident: VivaIncident) -> None:
        """Insert or update an incident and synchronize JSON log."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO incidents (
                    event_id, video_name, event_type, severity,
                    video_timestamp_sec, involved_objects_json, min_ttc_sec,
                    overlap_iou, speed_drop_pct, risk_score, lighting,
                    summary_text, screenshots_json, created_at,
                    max_impact_speed_kmh, involved_speeds_json,
                    faulty_party, affected_party, fault_confidence,
                    fault_score, fault_reason, fault_disclaimer
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    video_name=excluded.video_name,
                    event_type=excluded.event_type,
                    severity=excluded.severity,
                    video_timestamp_sec=excluded.video_timestamp_sec,
                    involved_objects_json=excluded.involved_objects_json,
                    min_ttc_sec=excluded.min_ttc_sec,
                    overlap_iou=excluded.overlap_iou,
                    speed_drop_pct=excluded.speed_drop_pct,
                    risk_score=excluded.risk_score,
                    lighting=excluded.lighting,
                    summary_text=excluded.summary_text,
                    screenshots_json=excluded.screenshots_json,
                    max_impact_speed_kmh=excluded.max_impact_speed_kmh,
                    involved_speeds_json=excluded.involved_speeds_json,
                    faulty_party=excluded.faulty_party,
                    affected_party=excluded.affected_party,
                    fault_confidence=excluded.fault_confidence,
                    fault_score=excluded.fault_score,
                    fault_reason=excluded.fault_reason,
                    fault_disclaimer=excluded.fault_disclaimer
                """,
                (
                    incident.event_id,
                    incident.video_name,
                    incident.event_type,
                    incident.severity,
                    incident.video_timestamp_sec,
                    json.dumps(incident.involved_objects),
                    incident.min_ttc_sec,
                    incident.overlap_iou,
                    incident.speed_drop_pct,
                    incident.risk_score,
                    incident.lighting,
                    incident.summary_text,
                    json.dumps(incident.screenshots),
                    incident.created_at,
                    incident.max_impact_speed_kmh,
                    json.dumps(incident.involved_speeds_kmh),
                    incident.faulty_party,
                    incident.affected_party,
                    incident.fault_confidence,
                    incident.fault_score,
                    incident.fault_reason,
                    incident.fault_disclaimer,
                ),
            )
            conn.commit()
            self._sync_json_unlocked(conn)

    def update_post_screenshot(self, event_id: str, post_path: str) -> None:
        """Attach asynchronous post-impact screenshot path to an existing incident."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT screenshots_json FROM incidents WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            if row is None:
                return
            shots = json.loads(row["screenshots_json"])
            shots["post"] = post_path
            conn.execute(
                "UPDATE incidents SET screenshots_json = ? WHERE event_id = ?",
                (json.dumps(shots), event_id),
            )
            conn.commit()
            self._sync_json_unlocked(conn)

    def list_incidents(
        self,
        event_type: str | None = None,
        severity: str | None = None,
        lighting: str | None = None,
        video_name: str | None = None,
        limit: int | None = None,
    ) -> list[VivaIncident]:
        """Return incidents ordered newest first, with optional SQL filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if lighting:
            clauses.append("lighting = ?")
            params.append(lighting)
        if video_name:
            clauses.append("video_name = ?")
            params.append(video_name)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""
        sql = (
            f"SELECT * FROM incidents {where_sql} "
            f"ORDER BY created_at DESC, video_timestamp_sec DESC {limit_sql}"
        )
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_incident(r) for r in rows]

    def get_incident(self, event_id: str) -> VivaIncident | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM incidents WHERE event_id = ?", (event_id,)).fetchone()
            return self._row_to_incident(row) if row is not None else None

    def clear_incidents(self) -> None:
        """Delete all logged incidents from SQLite and reset JSON log."""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM incidents")
            conn.commit()
            self._sync_json_unlocked(conn)

    def export_json_text(self) -> str:
        """Return formatted JSON string of all logged incidents."""
        incidents = self.list_incidents()
        return json.dumps([inc.model_dump(mode="json") for inc in incidents], indent=2)


# ==============================================================================
# STANDALONE BASE64 HTML EVIDENCE REPORT
# ==============================================================================


def _encode_image_data_uri(path_str: str) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def generate_html_report(
    incidents: list[VivaIncident],
    title: str = "VisionCore Portable Viva — Traffic Safety Evidence Report",
) -> str:
    """
    Generate a self-contained HTML report with base64-embedded pre/peak/post
    JPEG screenshots so it renders cleanly offline in any browser.
    """
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    total = len(incidents)
    accidents = sum(1 for i in incidents if i.event_type == "ACCIDENT")
    near_misses = sum(1 for i in incidents if i.event_type == "NEAR_MISS")
    critical = sum(1 for i in incidents if i.severity == "CRITICAL")
    videos = sorted({i.video_name for i in incidents})

    cards_html: list[str] = []
    for inc in incidents:
        is_acc = inc.event_type == "ACCIDENT"
        badge_cls = "badge-accident" if is_acc else "badge-nearmiss"
        sev_cls = f"sev-{inc.severity.lower()}"
        ttc_disp = f"{inc.min_ttc_sec:.2f}s" if inc.min_ttc_sec is not None else "N/A"
        objs_disp = ", ".join(html.escape(o) for o in inc.involved_objects) or "N/A"
        max_spd_disp = (
            f"{inc.max_impact_speed_kmh:.1f} km/h" if inc.max_impact_speed_kmh > 0 else "N/A"
        )

        fault_html = ""
        if inc.faulty_party or inc.involved_speeds_kmh:
            spd_cells = "".join(
                f'<span class="spd-chip">{html.escape(obj)}: <strong>{spd:.1f} km/h</strong></span>'
                for obj, spd in inc.involved_speeds_kmh.items()
            )
            fault_badge = (
                f'<div class="fault-head"><span class="badge {badge_cls}">Likely Faulty Party: {html.escape(inc.faulty_party)}</span> '
                f'<span class="badge sev-medium">Confidence: {html.escape(inc.fault_confidence or "N/A")} ({inc.fault_score}/100)</span></div>'
                if inc.faulty_party
                else ""
            )
            reason_line = (
                f'<div class="fault-reason">{html.escape(inc.fault_reason)}</div>'
                if inc.fault_reason
                else ""
            )
            spd_line = (
                f'<div class="spd-row"><span class="spd-lbl">Est. Speed (km/h):</span> {spd_cells}</div>'
                if spd_cells
                else ""
            )
            disc_line = (
                f'<div class="fault-disc">{html.escape(inc.fault_disclaimer)}</div>'
                if inc.faulty_party
                else ""
            )
            fault_html = (
                f'<div class="fault-box">{fault_badge}{reason_line}{spd_line}{disc_line}</div>'
            )

        shot_blocks: list[str] = []
        for slot_key, slot_label in (
            ("pre", "01 Pre-Impact (~-0.5s)"),
            ("peak", "02 Peak Trigger"),
            ("post", "03 Post-Impact (+0.5s)"),
        ):
            uri = _encode_image_data_uri(inc.screenshots.get(slot_key, ""))
            if uri:
                shot_blocks.append(
                    f"""
                    <div class="shot">
                      <div class="shot-label">{html.escape(slot_label)}</div>
                      <img src="{uri}" alt="{html.escape(inc.event_id)} {html.escape(slot_label)}" />
                    </div>
                    """
                )
            else:
                shot_blocks.append(
                    f"""
                    <div class="shot shot-missing">
                      <div class="shot-label">{html.escape(slot_label)}</div>
                      <div class="missing-box">Frame not captured</div>
                    </div>
                    """
                )

        cards_html.append(
            f"""
            <article class="card">
              <div class="card-head">
                <div>
                  <span class="badge {badge_cls}">{html.escape(inc.event_type.replace("_", " "))}</span>
                  <span class="badge {sev_cls}">{html.escape(inc.severity)}</span>
                  <code class="eid">{html.escape(inc.event_id)}</code>
                </div>
                <div class="meta-right">
                  <span>Video: <strong>{html.escape(inc.video_name)}</strong></span>
                  <span>Time: <strong>{inc.video_timestamp_sec:.2f}s</strong></span>
                  <span>Lighting: <strong>{html.escape(inc.lighting.upper())}</strong></span>
                </div>
              </div>
              <p class="summary">{html.escape(inc.summary_text)}</p>
              {fault_html}
              <div class="metrics">
                <div><span>Involved</span><strong>{objs_disp}</strong></div>
                <div><span>Est. Speed (Max)</span><strong>{max_spd_disp}</strong></div>
                <div><span>Risk Score</span><strong>{inc.risk_score}/100</strong></div>
                <div><span>Min TTC</span><strong>{ttc_disp}</strong></div>
                <div><span>Overlap IoU</span><strong>{inc.overlap_iou:.2f}</strong></div>
                <div><span>Speed Drop</span><strong>{inc.speed_drop_pct:.1f}%</strong></div>
              </div>
              <div class="shots-grid">
                {"".join(shot_blocks)}
              </div>
            </article>
            """
        )

    empty_notice = (
        '<p class="empty">No incidents recorded yet. Process a traffic video in Live Monitor first.</p>'
        if not incidents
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #0b111e; --panel: #131c2e; --border: #25334d;
    --text: #eef3fb; --muted: #98a9c4;
    --red: #ef4444; --amber: #f59e0b; --cyan: #38bdf8; --green: #22c55e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  .container {{ max-width: 1180px; margin: 0 auto; }}
  header {{
    background: linear-gradient(135deg, #131f36, #0f1728);
    border: 1px solid var(--border); border-radius: 14px; padding: 22px 26px; margin-bottom: 22px;
  }}
  h1 {{ margin: 0 0 6px 0; font-size: 1.55rem; letter-spacing: -0.01em; }}
  .sub {{ color: var(--muted); font-size: 0.92rem; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 18px 0 24px 0; }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }}
  .kpi span {{ display: block; color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi strong {{ font-size: 1.5rem; margin-top: 4px; display: block; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 18px 20px; margin-bottom: 18px;
  }}
  .card-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; }}
  .meta-right {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.88rem; color: var(--muted); }}
  .meta-right strong {{ color: var(--text); }}
  .badge {{
    display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.75rem;
    font-weight: 700; letter-spacing: 0.03em; margin-right: 6px;
  }}
  .badge-accident {{ background: rgba(239, 68, 68, 0.2); color: #fca5a5; border: 1px solid var(--red); }}
  .badge-nearmiss {{ background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid var(--amber); }}
  .sev-critical {{ background: rgba(239, 68, 68, 0.35); color: #fff; }}
  .sev-high {{ background: rgba(249, 115, 22, 0.25); color: #fdba74; }}
  .sev-medium {{ background: rgba(56, 189, 248, 0.2); color: #7dd3fc; }}
  code.eid {{ background: #0b111e; border: 1px solid var(--border); padding: 2px 8px; border-radius: 6px; font-size: 0.82rem; color: var(--cyan); }}
  .summary {{ margin: 12px 0; font-size: 0.96rem; }}
  .metrics {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px;
    background: #0d1423; border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; margin-bottom: 14px;
  }}
  .metrics span {{ display: block; font-size: 0.75rem; color: var(--muted); }}
  .metrics strong {{ font-size: 0.95rem; }}
  .shots-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
  @media (max-width: 780px) {{ .shots-grid {{ grid-template-columns: 1fr; }} }}
  .shot {{ background: #0b111e; border: 1px solid var(--border); border-radius: 10px; padding: 8px; }}
  .shot-label {{ font-size: 0.78rem; color: var(--muted); margin-bottom: 6px; font-weight: 600; }}
  .shot img {{ width: 100%; height: auto; border-radius: 6px; display: block; }}
  .missing-box {{ padding: 40px 10px; text-align: center; color: var(--muted); font-size: 0.85rem; }}
  .empty {{ color: var(--muted); text-align: center; padding: 36px; border: 1px dashed var(--border); border-radius: 12px; }}
  .fault-box {{ background: #0d1423; border: 1px solid var(--border); border-left: 3px solid var(--red); border-radius: 10px; padding: 10px 14px; margin-bottom: 12px; }}
  .fault-head {{ margin-bottom: 6px; }}
  .fault-reason {{ font-size: 0.9rem; color: #e2e8f0; margin-bottom: 6px; }}
  .spd-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 4px; }}
  .spd-lbl {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; }}
  .spd-chip {{ background: #131c2e; border: 1px solid var(--border); border-radius: 6px; padding: 2px 8px; font-size: 0.82rem; }}
  .fault-disc {{ margin-top: 6px; font-size: 0.75rem; color: var(--muted); font-style: italic; }}
</style>
</head>
<body>
  <div class="container">
    <header>
      <h1>{html.escape(title)}</h1>
      <div class="sub">Generated {html.escape(generated)} &bull; Self-contained offline evidence bundle (Base64 embedded frames) &bull; Videos: {html.escape(", ".join(videos) or "None")}</div>
    </header>
    <section class="kpis">
      <div class="kpi"><span>Total Incidents</span><strong>{total}</strong></div>
      <div class="kpi"><span>Accidents Detected</span><strong style="color: var(--red)">{accidents}</strong></div>
      <div class="kpi"><span>Near-Miss Risks</span><strong style="color: var(--amber)">{near_misses}</strong></div>
      <div class="kpi"><span>Critical Severity</span><strong>{critical}</strong></div>
    </section>
    {empty_notice}
    {"".join(cards_html)}
  </div>
</body>
</html>
"""


# ==============================================================================
# OFFLINE-SAFE HYBRID RAG COPILOT
# ==============================================================================

_OBJECT_ALIASES: dict[str, tuple[str, ...]] = {
    "person": ("pedestrian", "pedestrians", "person", "people", "walker", "walkers", "foot"),
    "bicycle": ("bicycle", "bicycles", "cyclist", "cyclists", "bike", "bikes", "cycling"),
    "motorcycle": (
        "motorcycle",
        "motorcycles",
        "motorbike",
        "motorbikes",
        "biker",
        "bikers",
        "moped",
        "two-wheeler",
        "two-wheelers",
    ),
    "car": ("car", "cars", "sedan", "suv", "automobile"),
    "bus": ("bus", "buses", "coach", "transit"),
    "truck": ("truck", "trucks", "lorry", "lorries", "semi", "freight"),
}

_STOP_AND_COMMAND_WORDS: set[str] = {
    "a",
    "about",
    "above",
    "after",
    "all",
    "also",
    "an",
    "and",
    "any",
    "are",
    "around",
    "at",
    "be",
    "before",
    "below",
    "between",
    "both",
    "by",
    "can",
    "check",
    "count",
    "could",
    "data",
    "describe",
    "details",
    "detected",
    "did",
    "display",
    "do",
    "does",
    "during",
    "each",
    "either",
    "event",
    "events",
    "every",
    "explain",
    "find",
    "footage",
    "for",
    "from",
    "get",
    "give",
    "had",
    "happened",
    "has",
    "have",
    "here",
    "how",
    "i",
    "in",
    "incident",
    "incidents",
    "info",
    "information",
    "into",
    "involved",
    "involving",
    "is",
    "it",
    "last",
    "latest",
    "less",
    "list",
    "log",
    "logged",
    "many",
    "me",
    "more",
    "most",
    "much",
    "my",
    "near",
    "not",
    "number",
    "occurred",
    "of",
    "on",
    "only",
    "or",
    "other",
    "over",
    "overall",
    "please",
    "query",
    "recent",
    "recorded",
    "report",
    "risk",
    "risks",
    "safety",
    "same",
    "search",
    "sec",
    "second",
    "seconds",
    "should",
    "show",
    "some",
    "such",
    "summarize",
    "summary",
    "tell",
    "than",
    "that",
    "the",
    "their",
    "there",
    "these",
    "this",
    "those",
    "to",
    "total",
    "ttc",
    "under",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "will",
    "with",
    "within",
    "would",
    "you",
    "dangerous",
    "interaction",
    "interactions",
    "vehicle",
    "vehicles",
    "vru",
    "vrus",
    "traffic",
}

_FILTER_VOCAB: set[str] = {
    "accident",
    "accidents",
    "crash",
    "crashes",
    "collision",
    "collisions",
    "impact",
    "impacts",
    "near-miss",
    "near-misses",
    "nearmiss",
    "miss",
    "misses",
    "critical",
    "high",
    "medium",
    "severity",
    "night",
    "nighttime",
    "dusk",
    "evening",
    "day",
    "daytime",
    "daylight",
    "fault",
    "faulty",
    "caused",
    "cause",
    "blame",
    "responsible",
    "liable",
    "party",
    "speed",
    "speeds",
    "fast",
    "faster",
    "fastest",
    "speeding",
    "overspeeding",
    "velocity",
    "kmh",
    "km/h",
}
for _aliases in _OBJECT_ALIASES.values():
    _FILTER_VOCAB.update(_aliases)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def parse_viva_query(query: str) -> tuple[dict[str, Any], list[str]]:
    """
    Parse natural language query into structured metadata filters plus
    substantive unmapped terms (used to verify grounding / trigger abstention).
    """
    q_lower = query.lower()
    filters: dict[str, Any] = {}

    has_near_miss = bool(re.search(r"\bnear[-\s]?miss(?:es)?\b|\bclose call", q_lower))
    has_accident = bool(
        re.search(r"\b(?:accident|accidents|crash|crashes|collision|collisions|impact)\b", q_lower)
    )
    if has_accident and not has_near_miss:
        filters["event_type"] = "ACCIDENT"
    elif has_near_miss and not has_accident:
        filters["event_type"] = "NEAR_MISS"

    matched_classes: list[str] = []
    for cls_name, aliases in _OBJECT_ALIASES.items():
        if any(re.search(rf"\b{re.escape(alias)}\b", q_lower) for alias in aliases):
            matched_classes.append(cls_name)
    if "two-wheeler" in q_lower or "two wheeler" in q_lower:
        for c in ("bicycle", "motorcycle"):
            if c not in matched_classes:
                matched_classes.append(c)
    if matched_classes:
        filters["object_classes"] = matched_classes

    if re.search(r"\bcritical\b", q_lower):
        filters["severity"] = "CRITICAL"
    elif re.search(r"\bhigh\b", q_lower):
        filters["severity"] = "HIGH"
    elif re.search(r"\bmedium\b", q_lower):
        filters["severity"] = "MEDIUM"

    if re.search(r"\b(?:night|nighttime)\b", q_lower):
        filters["lighting"] = "night"
    elif re.search(r"\b(?:dusk|evening|twilight|sunset)\b", q_lower):
        filters["lighting"] = "dusk"
    elif re.search(r"\b(?:day|daytime|daylight)\b", q_lower):
        filters["lighting"] = "day"

    ttc_match = re.search(
        r"(?:ttc\s*(?:<|<=|under|below|less\s+than)\s*|within\s+)(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)?",
        q_lower,
    )
    if ttc_match:
        filters["max_ttc_sec"] = float(ttc_match.group(1))

    if re.search(r"\b(?:fault|faulty|caused|cause|blame|responsible|liable)\b", q_lower):
        filters["focus"] = "fault_attribution"
    if re.search(
        r"\b(?:speed|speeds|fast|faster|fastest|speeding|overspeeding|velocity|kmh|km/h)\b", q_lower
    ):
        filters["speed_focus"] = True
        if re.search(r"\bfastest\b", q_lower):
            filters["sort_by"] = "speed"

    # Extract remaining substantive terms not covered by stopwords/filter vocab/numbers
    tokens = _tokenize(q_lower)
    substantive: list[str] = []
    for tok in tokens:
        if tok in _STOP_AND_COMMAND_WORDS or tok in _FILTER_VOCAB:
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?s?", tok):
            continue
        if len(tok) >= 3:
            substantive.append(tok)

    return filters, substantive


def _incident_searchable_text(inc: VivaIncident) -> str:
    speeds_str = " ".join(f"{k} {v:.1f} km/h" for k, v in inc.involved_speeds_kmh.items())
    return " ".join(
        [
            inc.event_id,
            inc.video_name,
            inc.event_type,
            inc.event_type.replace("_", " "),
            inc.severity,
            inc.lighting,
            " ".join(inc.involved_objects),
            inc.summary_text,
            inc.faulty_party,
            inc.affected_party,
            inc.fault_reason,
            speeds_str,
            f"max speed {inc.max_impact_speed_kmh:.1f} km/h"
            if inc.max_impact_speed_kmh > 0
            else "",
        ]
    ).lower()


def _matches_metadata(inc: VivaIncident, filters: dict[str, Any]) -> bool:
    if "event_type" in filters and inc.event_type != filters["event_type"]:
        return False
    if "severity" in filters and inc.severity != filters["severity"]:
        return False
    if "lighting" in filters and inc.lighting != filters["lighting"]:
        return False
    if "max_ttc_sec" in filters and (
        inc.min_ttc_sec is None or inc.min_ttc_sec > float(filters["max_ttc_sec"])
    ):
        return False
    if "object_classes" in filters:
        required_classes = set(filters["object_classes"])
        inc_classes = {obj.split("#")[0].strip().lower() for obj in inc.involved_objects}
        if not (inc_classes & required_classes):
            return False
    return True


def _term_present_in_text(term: str, doc_tokens: set[str], doc_text: str) -> bool:
    if term in doc_tokens:
        return True
    if term.endswith("s") and term[:-1] in doc_tokens:
        return True
    if f"{term}s" in doc_tokens:
        return True
    return bool(len(term) >= 5 and term in doc_text)


def _bm25_rank(
    query: str,
    candidates: list[VivaIncident],
    top_k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[VivaIncident, float]]:
    """Pure-Python Lucene-IDF BM25 ranking over filtered incidents."""
    if not candidates:
        return []

    q_tokens = _tokenize(query)
    docs_tokens = [_tokenize(_incident_searchable_text(inc)) for inc in candidates]
    n_docs = len(docs_tokens)
    avgdl = sum(len(dt) for dt in docs_tokens) / max(n_docs, 1)

    df: Counter[str] = Counter()
    for dt in docs_tokens:
        for tok in set(dt):
            df[tok] += 1

    scored: list[tuple[VivaIncident, float]] = []
    for inc, dt in zip(candidates, docs_tokens, strict=False):
        tf = Counter(dt)
        dl = len(dt)
        score = 0.0
        for qtok in q_tokens:
            f = tf.get(qtok, 0)
            if f == 0:
                continue
            # Strictly positive smoothed IDF (works even when N=1)
            idf = math.log(1.0 + (n_docs - df[qtok] + 0.5) / (df[qtok] + 0.5))
            denom = f + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
            score += idf * ((f * (k1 + 1.0)) / max(denom, 1e-6))

        # Tie-breaker: higher risk_score & newer timestamp
        tie = inc.risk_score * 1e-4 + inc.video_timestamp_sec * 1e-6
        scored.append((inc, score + tie))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_k]


def _verify_llm_citations(
    raw_answer: str,
    retrieved: list[VivaIncident],
) -> tuple[str, list[str]]:
    """Strip any fabricated event_ids not in retrieved set and collect verified IDs."""
    valid_map = {inc.event_id: inc for inc in retrieved}
    mentioned = re.findall(r"\[([^\]]+)\]", raw_answer)
    verified_ids: list[str] = []
    cleaned = raw_answer

    for token in mentioned:
        tok = token.strip()
        if tok in valid_map:
            if tok not in verified_ids:
                verified_ids.append(tok)
        elif tok.startswith(("viva_", "evt_")):
            cleaned = cleaned.replace(f"[{token}]", "[unverified-removed]")

    if not verified_ids and retrieved:
        # Enforce explicit grounding by appending primary retrieved citation
        verified_ids = [retrieved[0].event_id]

    return cleaned, verified_ids


class VivaSafetyCopilot:
    """
    Offline-safe hybrid RAG copilot over SQLite-logged Viva incidents.
    Uses metadata filtering + pure-Python BM25 + strict grounding/abstention,
    with optional OpenAI-compatible generation when an API key is supplied.
    """

    ABSTAIN_MESSAGE = "No matching incidents found in the logged footage."

    def __init__(self, store: VivaIncidentStore) -> None:
        self.store = store

    def ask(
        self,
        query: str,
        top_k: int = 5,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "gpt-4o-mini",
    ) -> RAGCopilotResponse:
        start = time.perf_counter()
        filters, substantive_terms = parse_viva_query(query)
        all_incidents = self.store.list_incidents()

        filtered = [inc for inc in all_incidents if _matches_metadata(inc, filters)]

        # Require substantive non-filter terms (e.g. "snowstorm", "airbag") to ground in records
        if substantive_terms and filtered:
            grounded_subset: list[VivaIncident] = []
            for inc in filtered:
                text = _incident_searchable_text(inc)
                toks = set(_tokenize(text))
                if all(_term_present_in_text(t, toks, text) for t in substantive_terms):
                    grounded_subset.append(inc)
            filtered = grounded_subset

        if not filtered:
            latency_ms = (time.perf_counter() - start) * 1000.0
            return RAGCopilotResponse(
                query=query,
                answer=self.ABSTAIN_MESSAGE,
                cited_event_ids=[],
                cited_incidents=[],
                abstained=True,
                parsed_filters=filters,
                latency_ms=round(latency_ms, 2),
                mode="offline_bm25_hybrid",
            )

        if filters.get("sort_by") == "speed":
            filtered_sorted = sorted(
                filtered,
                key=lambda inc: (inc.max_impact_speed_kmh, inc.risk_score),
                reverse=True,
            )
            top_incidents = filtered_sorted[:top_k]
        else:
            ranked = _bm25_rank(query, filtered, top_k=top_k)
            top_incidents = [inc for inc, _ in ranked]
        cited_ids = [inc.event_id for inc in top_incidents]

        cleaned_key = (api_key or "").strip()
        if cleaned_key:
            llm_resp = self._generate_with_openai(
                query=query,
                retrieved=top_incidents,
                api_key=cleaned_key,
                base_url=base_url,
                model=model,
            )
            if llm_resp is not None:
                answer_text, verified_ids, used_mode = llm_resp
                cited_map = {inc.event_id: inc for inc in top_incidents}
                cited_objs = [cited_map[eid] for eid in verified_ids if eid in cited_map]
                latency_ms = (time.perf_counter() - start) * 1000.0
                return RAGCopilotResponse(
                    query=query,
                    answer=answer_text,
                    cited_event_ids=verified_ids,
                    cited_incidents=cited_objs,
                    abstained=False,
                    parsed_filters=filters,
                    latency_ms=round(latency_ms, 2),
                    mode=used_mode,
                )

        # Deterministic offline executive summary
        acc_n = sum(1 for i in filtered if i.event_type == "ACCIDENT")
        nm_n = sum(1 for i in filtered if i.event_type == "NEAR_MISS")
        lines = [
            f"Found **{len(filtered)}** matching incident(s) "
            f"({acc_n} accident(s), {nm_n} near-miss(es)). Top cited evidence:"
        ]
        for inc in top_incidents:
            ttc_str = f"{inc.min_ttc_sec:.2f}s" if inc.min_ttc_sec is not None else "N/A"
            objs = ", ".join(inc.involved_objects)
            spd_str = (
                f", Est. Max Speed `{inc.max_impact_speed_kmh:.1f} km/h`"
                if inc.max_impact_speed_kmh > 0
                else ""
            )
            fault_str = (
                f" | Likely Faulty Party: **{inc.faulty_party}** ({inc.fault_confidence})"
                if inc.faulty_party
                else ""
            )
            lines.append(
                f"- **[{inc.event_id}]** `{inc.event_type}` ({inc.severity}, {inc.lighting}) "
                f"at **{inc.video_timestamp_sec:.1f}s** in `{inc.video_name}` — "
                f"{objs} | Risk `{inc.risk_score}/100`, TTC `{ttc_str}`, "
                f"IoU `{inc.overlap_iou:.2f}`, Speed Drop `{inc.speed_drop_pct:.1f}%`"
                f"{spd_str}{fault_str}. {inc.summary_text}"
            )

        latency_ms = (time.perf_counter() - start) * 1000.0
        return RAGCopilotResponse(
            query=query,
            answer="\n".join(lines),
            cited_event_ids=cited_ids,
            cited_incidents=top_incidents,
            abstained=False,
            parsed_filters=filters,
            latency_ms=round(latency_ms, 2),
            mode="offline_bm25_hybrid",
        )

    def _generate_with_openai(
        self,
        query: str,
        retrieved: list[VivaIncident],
        api_key: str,
        base_url: str | None,
        model: str,
    ) -> tuple[str, list[str], str] | None:
        try:
            from openai import OpenAI
        except ImportError:
            return None

        context_lines = []
        for inc in retrieved:
            ttc = f"{inc.min_ttc_sec:.2f}s" if inc.min_ttc_sec is not None else "N/A"
            context_lines.append(
                f"[{inc.event_id}] type={inc.event_type}, severity={inc.severity}, "
                f"video={inc.video_name}, time={inc.video_timestamp_sec:.2f}s, "
                f"objects={inc.involved_objects}, speeds_kmh={inc.involved_speeds_kmh}, "
                f"max_speed_kmh={inc.max_impact_speed_kmh:.1f}, faulty_party={inc.faulty_party}, "
                f"fault_confidence={inc.fault_confidence}, ttc={ttc}, iou={inc.overlap_iou:.2f}, "
                f"speed_drop={inc.speed_drop_pct:.1f}%, risk={inc.risk_score}, "
                f"lighting={inc.lighting}, summary={inc.summary_text}"
            )

        sys_prompt = (
            "You are the VisionCore Traffic Safety Copilot. Answer the user's question "
            "using ONLY the provided incident context. Cite every factual claim with "
            "[event_id] using exact event_ids from the context. Never invent IDs or details."
        )
        user_prompt = f"Query: {query}\n\nLogged Incidents:\n" + "\n".join(context_lines)

        try:
            client = OpenAI(
                api_key=api_key,
                base_url=(base_url or "https://api.openai.com/v1").strip(),
                timeout=20.0,
            )
            resp = client.chat.completions.create(
                model=model.strip() or "gpt-4o-mini",
                temperature=0.1,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            raw = (resp.choices[0].message.content or "").strip()
            if not raw:
                return None
            cleaned, verified = _verify_llm_citations(raw, retrieved)
            return cleaned, verified, f"openai_verified ({model})"
        except Exception:
            return None


# ==============================================================================
# DETERMINISTIC SELF-TEST SUITE FOR EVAL SCORECARD TAB
# ==============================================================================


def run_viva_self_test(
    onnx_model_path: str | Path = "models/yolov8n.onnx",
    onnx_runs: int = 15,
) -> dict[str, Any]:
    """
    Fast deterministic self-test for Tab 3 (Eval Scorecard):
    1. Benchmarks ONNX CPU inference latency & output parsing on a synthetic 640x480 frame.
    2. Runs a 15-query golden retrieval / citation / abstention suite against an isolated
       temporary SQLite database (zero impact on live user incidents).
    """
    import tempfile

    import numpy as np

    from visioncore.viva.onnx_detector import ONNXYOLODetector

    # 1. ONNX CPU Latency Benchmark
    detector = ONNXYOLODetector(model_path=onnx_model_path)
    detector.warmup((480, 640))
    rng = np.random.default_rng(42)
    synthetic = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)

    latencies_ms: list[float] = []
    for i in range(onnx_runs):
        res = detector.predict(synthetic, frame_idx=i, timestamp_sec=i / 30.0)
        latencies_ms.append(res.inference_time_ms)

    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / max(mean_ms, 1e-3)

    # 2. 15-Query Golden Retrieval / Citation / Abstention Benchmark on isolated SQLite
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        store = VivaIncidentStore(
            db_path=tmp_path / "golden.db",
            json_path=tmp_path / "golden.json",
        )

        golden_incidents = [
            VivaIncident(
                event_id="viva_gold_01",
                video_name="crosswalk_day.mp4",
                event_type="NEAR_MISS",
                severity="CRITICAL",
                video_timestamp_sec=4.2,
                involved_objects=["car #2", "person #5"],
                min_ttc_sec=0.8,
                overlap_iou=0.04,
                speed_drop_pct=18.0,
                risk_score=76,
                lighting="day",
                summary_text="Critical pedestrian near-miss at crosswalk during day with car #2.",
            ),
            VivaIncident(
                event_id="viva_gold_02",
                video_name="intersection_night.mp4",
                event_type="ACCIDENT",
                severity="CRITICAL",
                video_timestamp_sec=11.5,
                involved_objects=["truck #1", "person #8"],
                min_ttc_sec=0.0,
                overlap_iou=0.28,
                speed_drop_pct=64.0,
                risk_score=95,
                lighting="night",
                summary_text="Collision detected at intersection involving truck #1 and pedestrian person #8 at night.",
            ),
            VivaIncident(
                event_id="viva_gold_03",
                video_name="bikelane_dusk.mp4",
                event_type="NEAR_MISS",
                severity="HIGH",
                video_timestamp_sec=7.0,
                involved_objects=["car #4", "bicycle #3"],
                min_ttc_sec=1.1,
                overlap_iou=0.02,
                speed_drop_pct=12.0,
                risk_score=68,
                lighting="dusk",
                summary_text="High severity cyclist near-miss at bike lane during dusk with car #4.",
            ),
            VivaIncident(
                event_id="viva_gold_04",
                video_name="arterial_day.mp4",
                event_type="ACCIDENT",
                severity="HIGH",
                video_timestamp_sec=16.8,
                involved_objects=["bus #1", "car #7"],
                min_ttc_sec=0.0,
                overlap_iou=0.22,
                speed_drop_pct=55.0,
                risk_score=88,
                lighting="day",
                summary_text="Rear-end vehicle collision between bus #1 and car #7 during day.",
            ),
            VivaIncident(
                event_id="viva_gold_05",
                video_name="highway_dusk.mp4",
                event_type="NEAR_MISS",
                severity="MEDIUM",
                video_timestamp_sec=22.4,
                involved_objects=["car #9", "motorcycle #2"],
                min_ttc_sec=1.4,
                overlap_iou=0.0,
                speed_drop_pct=10.0,
                risk_score=58,
                lighting="dusk",
                summary_text="Motorcycle near-miss with merging car #9 at dusk.",
            ),
            VivaIncident(
                event_id="viva_gold_06",
                video_name="downtown_night.mp4",
                event_type="ACCIDENT",
                severity="CRITICAL",
                video_timestamp_sec=9.3,
                involved_objects=["car #3", "motorcycle #6"],
                min_ttc_sec=0.0,
                overlap_iou=0.31,
                speed_drop_pct=71.0,
                risk_score=96,
                lighting="night",
                summary_text="Nighttime intersection collision between car #3 and motorcycle #6.",
            ),
            VivaIncident(
                event_id="viva_gold_07",
                video_name="crosswalk_day.mp4",
                event_type="NEAR_MISS",
                severity="HIGH",
                video_timestamp_sec=14.1,
                involved_objects=["truck #5", "bicycle #9"],
                min_ttc_sec=0.95,
                overlap_iou=0.03,
                speed_drop_pct=20.0,
                risk_score=72,
                lighting="day",
                summary_text="Cyclist near-miss turning across truck #5 path during day.",
            ),
        ]
        for inc in golden_incidents:
            store.upsert_incident(inc)

        golden_queries: list[dict[str, Any]] = [
            # 10 answerable queries
            {
                "id": "gq01",
                "q": "Summarize all accidents detected",
                "expected": ["viva_gold_02", "viva_gold_04", "viva_gold_06"],
                "answerable": True,
            },
            {
                "id": "gq02",
                "q": "Show critical pedestrian near-misses",
                "expected": ["viva_gold_01"],
                "answerable": True,
            },
            {
                "id": "gq03",
                "q": "Find bicycle incidents at dusk",
                "expected": ["viva_gold_03"],
                "answerable": True,
            },
            {
                "id": "gq04",
                "q": "List motorcycle collisions at night",
                "expected": ["viva_gold_06"],
                "answerable": True,
            },
            {
                "id": "gq05",
                "q": "Show truck accidents at night",
                "expected": ["viva_gold_02"],
                "answerable": True,
            },
            {
                "id": "gq06",
                "q": "Find bus crashes during day",
                "expected": ["viva_gold_04"],
                "answerable": True,
            },
            {
                "id": "gq07",
                "q": "Show critical incidents with TTC under 1.0 seconds",
                "expected": ["viva_gold_01", "viva_gold_02", "viva_gold_06"],
                "answerable": True,
            },
            {
                "id": "gq08",
                "q": "List all cyclist near-misses",
                "expected": ["viva_gold_03", "viva_gold_07"],
                "answerable": True,
            },
            {
                "id": "gq09",
                "q": "Show medium severity motorcycle near-misses at dusk",
                "expected": ["viva_gold_05"],
                "answerable": True,
            },
            {
                "id": "gq10",
                "q": "Find pedestrian incidents at crosswalk",
                "expected": ["viva_gold_01"],
                "answerable": True,
            },
            # 5 unanswerable queries (abstention checks)
            {
                "id": "gq11",
                "q": "Any snowstorm truck crashes?",
                "expected": [],
                "answerable": False,
            },
            {
                "id": "gq12",
                "q": "What is the license plate of the car in the crash?",
                "expected": [],
                "answerable": False,
            },
            {
                "id": "gq13",
                "q": "How many incidents involved electric scooters?",
                "expected": [],
                "answerable": False,
            },
            {
                "id": "gq14",
                "q": "Show incidents with airbag deployment",
                "expected": [],
                "answerable": False,
            },
            {
                "id": "gq15",
                "q": "Predict tomorrow weather accidents",
                "expected": [],
                "answerable": False,
            },
        ]

        copilot = VivaSafetyCopilot(store)
        recalls: list[float] = []
        mrrs: list[float] = []
        cit_precs: list[float] = []
        abst_ok: list[float] = []
        rag_latencies: list[float] = []
        case_rows: list[dict[str, Any]] = []

        for gq in golden_queries:
            resp = copilot.ask(gq["q"], top_k=5)
            rag_latencies.append(resp.latency_ms)
            if gq["answerable"]:
                exp = set(gq["expected"])
                got = resp.cited_event_ids[:5]
                recall = len(set(got) & exp) / len(exp)
                rr = 0.0
                for rank, eid in enumerate(got, start=1):
                    if eid in exp:
                        rr = 1.0 / rank
                        break
                cit_prec = (len(set(got) & exp) / len(got)) if got else 0.0
                recalls.append(recall)
                mrrs.append(rr)
                cit_precs.append(cit_prec)
                abst_ok.append(1.0 if not resp.abstained else 0.0)
                passed = (not resp.abstained) and recall >= 1.0 and cit_prec >= 1.0
            else:
                passed = bool(resp.abstained) and len(resp.cited_event_ids) == 0
                abst_ok.append(1.0 if passed else 0.0)

            case_rows.append(
                {
                    "id": gq["id"],
                    "query": gq["query"] if "query" in gq else gq["q"],
                    "type": "Answerable" if gq["answerable"] else "Abstention",
                    "abstained": resp.abstained,
                    "cited_count": len(resp.cited_event_ids),
                    "latency_ms": resp.latency_ms,
                    "passed": passed,
                }
            )

    recall_5 = float(np.mean(recalls))
    mrr_5 = float(np.mean(mrrs))
    cit_precision = float(np.mean(cit_precs))
    abst_acc = float(np.mean(abst_ok))
    rag_p95_ms = float(np.percentile(rag_latencies, 95))

    gates = [
        {
            "gate": "ONNX CPU p95 Latency < 150 ms",
            "value": f"{p95_ms:.1f} ms",
            "passed": p95_ms < 150.0,
        },
        {"gate": "RAG Recall@5 >= 0.90", "value": f"{recall_5:.3f}", "passed": recall_5 >= 0.90},
        {"gate": "RAG MRR@5 >= 0.90", "value": f"{mrr_5:.3f}", "passed": mrr_5 >= 0.90},
        {
            "gate": "Citation Precision >= 0.90",
            "value": f"{cit_precision:.3f}",
            "passed": cit_precision >= 0.90,
        },
        {
            "gate": "Abstention Accuracy >= 0.95",
            "value": f"{abst_acc:.3f}",
            "passed": abst_acc >= 0.95,
        },
    ]

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cv": {
            "model": str(onnx_model_path),
            "provider": "CPUExecutionProvider",
            "runs": onnx_runs,
            "mean_ms": round(mean_ms, 2),
            "p50_ms": round(p50_ms, 2),
            "p95_ms": round(p95_ms, 2),
            "fps": round(fps, 1),
        },
        "rag": {
            "total_queries": len(golden_queries),
            "answerable_queries": 10,
            "unanswerable_queries": 5,
            "recall_at_5": round(recall_5, 3),
            "mrr_at_5": round(mrr_5, 3),
            "citation_precision": round(cit_precision, 3),
            "abstention_accuracy": round(abst_acc, 3),
            "p95_latency_ms": round(rag_p95_ms, 2),
            "cases": case_rows,
        },
        "gates": gates,
        "all_passed": all(g["passed"] for g in gates),
    }

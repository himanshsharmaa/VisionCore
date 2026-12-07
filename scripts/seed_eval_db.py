"""
Deterministic Synthetic Incident Seeder for VisionCore Evaluation.

Generates 60 realistic incidents matching golden_queries.json ground truth
for reproducible RAG evaluation.
"""
from __future__ import annotations

import asyncio
import json
import random
from datetime import datetime, timezone

from visioncore.config import settings
from visioncore.storage.mongo_client import MongoDB
from visioncore.storage.schemas import (
    EnvironmentMeta,
    EvidenceArtifact,
    IncidentDocument,
    LightingCondition,
    RiskMetrics,
    RiskSeverity,
)

# Deterministic seed for reproducibility
SEED = 42
random.seed(SEED)


# Predefined event IDs from golden_queries.json
ANSWERABLE_EVENT_IDS = {
    "q001": ["evt_ped_cross_crit_01", "evt_ped_cross_crit_02"],
    "q002": ["evt_bike_night_high_01", "evt_bike_night_high_02", "evt_bike_night_high_03"],
    "q003": ["evt_moto_egolane_day_01", "evt_moto_egolane_day_02"],
    "q004": ["evt_bike_inter_crit_01", "evt_bike_inter_high_01", "evt_bike_inter_high_02", "evt_bike_inter_med_01"],
    "q005": ["evt_ped_ttc_crit_01", "evt_ped_ttc_crit_02", "evt_ped_ttc_crit_03"],
    "q006": ["evt_cam01_high_01", "evt_cam01_high_02", "evt_cam01_high_03"],
    "q007": ["evt_bike_dusk_high_01", "evt_moto_dusk_high_01", "evt_moto_dusk_med_01", "evt_bike_dusk_high_02", "evt_moto_dusk_crit_01", "evt_bike_dusk_med_01"],
    "q008": ["evt_ped_cross_day_crit_01", "evt_ped_cross_day_crit_02"],
    "q009": ["evt_moto_egolane_night_high_01", "evt_moto_egolane_night_high_02"],
    "q010": ["evt_bike_ttc_under2_01", "evt_bike_ttc_under2_02", "evt_bike_ttc_under2_03", "evt_bike_ttc_under2_04"],
    "q011": ["evt_inter_dusk_crit_01", "evt_inter_dusk_crit_02", "evt_inter_dusk_crit_03"],
    "q012": ["evt_cam02_ped_high_01", "evt_cam02_ped_high_02"],
    "q013": ["evt_bike_blane_day_01", "evt_bike_blane_day_02", "evt_bike_blane_day_03"],
    "q014": ["evt_moto_night_crit_01", "evt_moto_night_crit_02"],
    "q015": ["evt_high_ttc_under3_01", "evt_high_ttc_under3_02", "evt_high_ttc_under3_03", "evt_high_ttc_under3_04", "evt_high_ttc_under3_05"],
    "q016": ["evt_ped_dusk_crit_01", "evt_ped_dusk_crit_02"],
    "q017": ["evt_moto_inter_01", "evt_moto_inter_02", "evt_moto_inter_03", "evt_moto_inter_04"],
    "q018": ["evt_bike_night_inter_high_01", "evt_bike_night_inter_high_02"],
    "q019": ["evt_cam03_crit_01", "evt_cam03_crit_02"],
    "q020": ["evt_ped_ttc_under1_01", "evt_ped_ttc_under1_02"],
    "q021": ["evt_bike_blane_night_high_01", "evt_bike_blane_night_high_02"],
    "q022": ["evt_moto_cross_dusk_01", "evt_moto_cross_dusk_02"],
    "q023": ["evt_cam01_crit_01", "evt_cam01_crit_02"],
    "q024": ["evt_ped_egolane_day_01", "evt_ped_egolane_day_02"],
    "q025": ["evt_cross_night_high_01", "evt_cross_night_high_02", "evt_cross_night_high_03", "evt_cross_night_high_04"],
    "q026": ["evt_bike_inter_day_crit_01", "evt_bike_inter_day_crit_02"],
    "q027": ["evt_cam04_ped_ttc2_01", "evt_cam04_ped_ttc2_02"],
    "q028": ["evt_moto_dusk_egolane_high_01"],
    "q029": ["evt_blane_crit_01", "evt_blane_crit_02"],
    "q030": ["evt_ped_night_ttc3_01", "evt_ped_night_ttc3_02", "evt_ped_night_ttc3_03"],
    "q031": ["evt_cam05_bike_01", "evt_cam05_bike_02", "evt_cam05_bike_03"],
    "q032": ["evt_inter_high_ttc2_01", "evt_inter_high_ttc2_02"],
    "q033": ["evt_cam02_ped_cross_crit_01"],
    "q034": ["evt_moto_day_01", "evt_moto_day_02", "evt_moto_day_03", "evt_moto_day_04", "evt_moto_day_05"],
    "q035": ["evt_ped_dusk_egolane_high_01", "evt_ped_dusk_egolane_high_02"],
    "q036": ["evt_inter_day_crit_01", "evt_inter_day_crit_02"],
    "q037": ["evt_bike_night_01", "evt_bike_night_02", "evt_bike_night_03", "evt_bike_night_04", "evt_bike_night_05", "evt_bike_night_06"],
    "q038": ["evt_ttc_under1_crit_01", "evt_ttc_under1_crit_02"],
    "q039": ["evt_ped_cross_01", "evt_ped_cross_02", "evt_ped_cross_03", "evt_ped_cross_04", "evt_ped_cross_05"],
    "q040": ["evt_moto_night_blane_high_01", "evt_moto_night_blane_high_02"],
    "q041": ["evt_cam06_crit_01", "evt_cam06_crit_02"],
    "q042": ["evt_ped_dusk_high_01", "evt_ped_dusk_high_02", "evt_ped_dusk_high_03"],
    "q043": ["evt_moto_cross_01", "evt_moto_cross_02", "evt_moto_cross_03"],
    "q044": ["evt_bike_night_blane_crit_01", "evt_bike_night_blane_crit_02"],
    "q045": ["evt_egolane_day_high_01", "evt_egolane_day_high_02", "evt_egolane_day_high_03", "evt_egolane_day_high_04"],
}


ZONES = ["crosswalk", "ego_lane", "intersection", "bike_lane"]
CAMERAS = [f"cam_{i:02d}" for i in range(1, 7)]

# Track all event IDs we need to create
ALL_EVENT_IDS = set()
for ids in ANSWERABLE_EVENT_IDS.values():
    ALL_EVENT_IDS.update(ids)

# Add some extra incidents for broader coverage
EXTRA_INCIDENTS = [
    "evt_extra_01", "evt_extra_02", "evt_extra_03", "evt_extra_04", "evt_extra_05",
]


def create_incident(
    event_id: str,
    vru_class: str,
    severity: RiskSeverity,
    zone: str,
    lighting: LightingCondition,
    camera_id: str,
    ttc_sec: float | None = None,
    track_id: int = 1,
) -> IncidentDocument:
    """Create a deterministic incident with all required fields."""

    # Generate deterministic bbox based on event_id hash
    seed_val = hash(event_id) % 10000
    random.seed(seed_val)

    cx = random.uniform(200, 440)
    cy = random.uniform(150, 330)
    w = random.uniform(40, 80)
    h = random.uniform(80, 160)

    bbox_xyxy = [cx - w/2, cy - h/2, cx + w/2, cy + h/2]
    bbox_history = [bbox_xyxy]
    confidence_history = [round(random.uniform(0.7, 0.98), 2)]

    # Generate deterministic timestamp
    days_offset = hash(event_id) % 30
    hours_offset = hash(event_id + "_h") % 24
    minutes_offset = hash(event_id + "_m") % 60
    base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
    timestamp_utc = base_time.replace(day=1 + days_offset, hour=hours_offset, minute=minutes_offset)

    # TTC determines severity if not specified
    if ttc_sec is None:
        if severity == RiskSeverity.CRITICAL:
            ttc_sec = round(random.uniform(0.5, 1.4), 1)
        elif severity == RiskSeverity.HIGH:
            ttc_sec = round(random.uniform(1.5, 2.9), 1)
        elif severity == RiskSeverity.MEDIUM:
            ttc_sec = round(random.uniform(3.0, 4.9), 1)
        else:
            ttc_sec = round(random.uniform(5.0, 15.0), 1)

    # Zone overlap
    zone_overlap_map = {
        "crosswalk": 0.7,
        "ego_lane": 0.5,
        "intersection": 0.6,
        "bike_lane": 0.8,
    }
    zone_overlap = zone_overlap_map.get(zone, 0.4)

    # Keyframe path
    keyframe_path = f"artifacts/keyframes/incident_{event_id}_peak.jpg"

    # Summary text for embedding
    ttc_str = f"{ttc_sec:.1f}s"
    summary = (
        f"{vru_class} (track #{track_id}) "
        f"{severity} near-miss at {camera_id}: "
        f"TTC={ttc_str}, zone overlap={zone_overlap:.0%}, "
        f"{lighting} lighting, "
        f"duration=100 frames"
    )

    # Restore random state
    random.seed(SEED)

    return IncidentDocument(
        event_id=event_id,
        timestamp_utc=timestamp_utc.isoformat(),
        camera_id=camera_id,
        vru_class=vru_class,
        risk=RiskMetrics(
            severity=severity,
            min_ttc_sec=ttc_sec,
            zone_overlap=zone_overlap,
            danger_zone=zone,
            track_id=track_id,
            track_age_frames=100,
            track_hits=95,
        ),
        environment=EnvironmentMeta(lighting=lighting),
        evidence=EvidenceArtifact(
            keyframe_path=keyframe_path,
            bbox_history=bbox_history,
            confidence_history=confidence_history,
        ),
        duration_frames=100,
        start_time_ms=0.0,
        end_time_ms=3333.0,
        summary_text=summary,
    )


def create_all_incidents() -> list[IncidentDocument]:
    """Create all incidents based on golden queries."""
    incidents = []

    # Create answerable incidents
    for query_id, event_ids in ANSWERABLE_EVENT_IDS.items():
        # Parse query_id to determine properties
        q_num = int(query_id[1:])

        for _i, event_id in enumerate(event_ids):
            # Determine properties from query_id patterns
            if q_num in [1, 5, 8, 16, 20, 24, 30, 33, 39, 42] or q_num in [2, 4, 7, 10, 13, 18, 21, 26, 31, 37, 44]:
                pass
            else:
                pass

            # Determine severity
            if "crit" in event_id or q_num in [1, 5, 8, 11, 14, 19, 23, 26, 29, 33, 36, 38, 41, 44]:
                severity = RiskSeverity.CRITICAL
            elif "high" in event_id or q_num in [2, 6, 9, 12, 15, 18, 25, 28, 32, 35, 40, 45]:
                severity = RiskSeverity.HIGH
            elif "med" in event_id or q_num in [4, 16, 22]:
                severity = RiskSeverity.MEDIUM
            else:
                severity = RiskSeverity.HIGH

            # Determine zone
            zone = "crosswalk"
            if "egolane" in event_id or q_num in [3, 9, 24, 28, 35]:
                zone = "ego_lane"
            elif "inter" in event_id or q_num in [4, 11, 17, 18, 25, 32, 36]:
                zone = "intersection"
            elif "blane" in event_id or q_num in [13, 21, 29, 40]:
                zone = "bike_lane"

            # Determine lighting
            if "night" in event_id or q_num in [2, 9, 14, 21, 25, 30, 37, 40, 44]:
                lighting = LightingCondition.NIGHT
            elif "dusk" in event_id or q_num in [7, 11, 16, 22, 28, 35, 42]:
                lighting = LightingCondition.DUSK
            else:
                lighting = LightingCondition.DAY

            # Camera
            if "cam01" in event_id or "cam_01" in event_id:
                camera_id = "cam_01"
            elif "cam02" in event_id or "cam_02" in event_id:
                camera_id = "cam_02"
            elif "cam03" in event_id:
                camera_id = "cam_03"
            elif "cam04" in event_id:
                camera_id = "cam_04"
            elif "cam05" in event_id:
                camera_id = "cam_05"
            elif "cam06" in event_id:
                camera_id = "cam_06"
            else:
                camera_id = random.choice(CAMERAS)

            # TTC
            ttc_sec = None
            if "ttc" in event_id:
                import re
                match = re.search(r'ttc(\d+)', event_id)
                if match:
                    ttc_sec = float(match.group(1))
                elif "under1" in event_id:
                    ttc_sec = 0.8
                elif "under2" in event_id or "under2" in event_id:
                    ttc_sec = 1.5
                elif "under3" in event_id:
                    ttc_sec = 2.5

            track_id = hash(event_id) % 100 + 1

            inc = create_incident(
                event_id=event_id,
                vru_class="person" if "ped" in event_id else ("bicycle" if "bike" in event_id else "motorcycle"),
                severity=severity,
                zone=zone,
                lighting=lighting,
                camera_id=camera_id,
                ttc_sec=ttc_sec,
                track_id=track_id,
            )
            incidents.append(inc)

    # Add extra incidents
    for i, event_id in enumerate(EXTRA_INCIDENTS):
        inc = create_incident(
            event_id=event_id,
            vru_class=random.choice(["person", "bicycle", "motorcycle"]),
            severity=random.choice([RiskSeverity.MEDIUM, RiskSeverity.HIGH]),
            zone=random.choice(ZONES),
            lighting=random.choice([LightingCondition.DAY, LightingCondition.DUSK, LightingCondition.NIGHT]),
            camera_id=random.choice(CAMERAS),
            track_id=100 + i,
        )
        incidents.append(inc)

    return incidents


async def seed_database() -> int:
    """Seed MongoDB with synthetic incidents."""
    await MongoDB.connect()

    db = MongoDB.get_database()
    incidents_coll = db["incidents"]

    # Clear existing
    await incidents_coll.delete_many({})

    # Create incidents
    incidents = create_all_incidents()

    # Insert
    docs = [inc.model_dump() for inc in incidents]
    for doc in docs:
        doc["embedding"] = [0.0] * settings.embedding.embedding_dimensions  # Placeholder

    if docs:
        await incidents_coll.insert_many(docs)

    # Create indexes
    await incidents_coll.create_index(
        [("vru_class", 1), ("risk.severity", 1), ("environment.lighting", 1),
         ("risk.min_ttc_sec", 1), ("timestamp_utc", -1)],
        name="idx_incidents_query"
    )
    await incidents_coll.create_index(
        [("event_id", 1)],
        unique=True,
        name="idx_incidents_event_id_unique"
    )
    await incidents_coll.create_index(
        [("track_id", 1), ("timestamp_utc", -1)],
        name="idx_incidents_track_time"
    )
    await incidents_coll.create_index(
        [("camera_id", 1), ("timestamp_utc", -1)],
        name="idx_incidents_camera_time"
    )

    await MongoDB.disconnect()

    print(f"Seeded {len(incidents)} incidents to MongoDB")
    return len(incidents)


async def verify_seed() -> None:
    """Verify seeded data matches golden queries."""
    await MongoDB.connect()
    db = MongoDB.get_database()
    incidents_coll = db["incidents"]

    # Load golden queries
    with open("visioncore/evals/golden_queries.json") as f:
        golden = json.load(f)

    total_expected = 0
    total_found = 0

    for query in golden["answerable_queries"]:
        expected_ids = set(query["expected_event_ids"])
        found_ids = set()

        for eid in expected_ids:
            doc = await incidents_coll.find_one({"event_id": eid})
            if doc:
                found_ids.add(eid)

        total_expected += len(expected_ids)
        total_found += len(found_ids)

        missing = expected_ids - found_ids
        if missing:
            print(f"MISSING for {query['id']}: {missing}")

    print(f"\nVerification: {total_found}/{total_expected} expected incidents found")

    # Total count
    total = await incidents_coll.count_documents({})
    print(f"Total incidents in DB: {total}")

    await MongoDB.disconnect()


def main():
    """Main entry point."""
    import argparse
    parser = argparse.ArgumentParser(description="Seed VisionCore evaluation database")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing data")
    args = parser.parse_args()

    if args.verify_only:
        asyncio.run(verify_seed())
    else:
        count = asyncio.run(seed_database())
        print(f"Seeding complete: {count} incidents inserted")
        asyncio.run(verify_seed())


if __name__ == "__main__":
    main()

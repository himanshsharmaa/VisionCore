"""
Structured Query Parser for VisionCore RAG.

Extracts structured metadata filters from natural language queries
before vector search with safe fallback to unfiltered search.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from visioncore.storage.schemas import LightingCondition, RiskSeverity, VRUClass

# ==============================================================================
# PARSED QUERY MODEL
# ==============================================================================

@dataclass(frozen=True, slots=True)
class ParsedQuery:
    """Structured query with extracted metadata filters."""
    original_query: str
    text_query: str  # Cleaned text for semantic search
    filters: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    is_ambiguous: bool = False


class QueryFilter(BaseModel):
    """Structured query filter model for validation."""
    vru_class: str | None = Field(default=None)
    severity: RiskSeverity | None = Field(default=None)
    lighting: LightingCondition | None = Field(default=None)
    max_ttc_sec: float | None = Field(default=None, gt=0)
    camera_id: str | None = Field(default=None)
    zone: str | None = Field(default=None)
    start_time: datetime | None = Field(default=None)
    end_time: datetime | None = Field(default=None)

    @field_validator("vru_class", mode="before")
    @classmethod
    def validate_vru_class(cls, v: str | None) -> str | None:
        if v is None:
            return None
        valid = [e.value for e in VRUClass]
        if v not in valid:
            raise ValueError(f"Invalid vru_class: {v}")
        return v

    @field_validator("lighting", mode="before")
    @classmethod
    def validate_lighting(cls, v: str | None) -> str | None:
        if v is None:
            return None
        valid = [e.value for e in LightingCondition]
        if v not in valid:
            raise ValueError(f"Invalid lighting: {v}")
        return v

    def to_mongo_filter(self) -> dict[str, Any]:
        """Convert to MongoDB query filter."""
        filter_dict = {}
        if self.vru_class:
            filter_dict["vru_class"] = self.vru_class
        if self.severity:
            filter_dict["risk.severity"] = self.severity
        if self.lighting:
            filter_dict["environment.lighting"] = self.lighting
        if self.max_ttc_sec is not None:
            filter_dict["risk.min_ttc_sec"] = {"$lte": self.max_ttc_sec}
        if self.camera_id:
            filter_dict["camera_id"] = self.camera_id
        if self.zone:
            filter_dict["risk.danger_zone"] = self.zone
        if self.start_time or self.end_time:
            time_filter = {}
            if self.start_time:
                time_filter["$gte"] = self.start_time
            if self.end_time:
                time_filter["$lte"] = self.end_time
            filter_dict["timestamp_utc"] = time_filter
        return filter_dict

    def to_qdrant_filter(self) -> dict[str, Any] | None:
        """Convert to Qdrant filter (keyword fields only)."""
        filter_dict = {}
        if self.vru_class:
            filter_dict["vru_class"] = self.vru_class
        if self.severity:
            filter_dict["risk.severity"] = self.severity
        if self.lighting:
            filter_dict["environment.lighting"] = self.lighting
        if self.camera_id:
            filter_dict["camera_id"] = self.camera_id
        # Note: Qdrant doesn't support range queries on payload directly
        # max_ttc_sec and time ranges will need post-filtering
        return filter_dict if filter_dict else None


# ==============================================================================
# QUERY PARSER
# ==============================================================================

class QueryParser:
    """
    Parse natural language queries into structured filters + semantic text.

    Uses keyword matching and regex patterns for reliable extraction.
    """

    # VRU class keywords
    VRU_KEYWORDS = {
        "person": ["pedestrian", "people", "person", "walker", "walking", "foot"],
        "bicycle": ["bike", "cyclist", "cycling", "bicycle", "e-bike", "ebike"],
        "motorcycle": ["motorcycle", "motorbike", "biker", "moped", "scooter", "two-wheeler"],
    }

    # Severity keywords
    SEVERITY_KEYWORDS = {
        RiskSeverity.CRITICAL: ["critical", "imminent", "collision", "crash", "hit", "emergency"],
        RiskSeverity.HIGH: ["high", "dangerous", "near-miss", "near miss", "close call"],
        RiskSeverity.MEDIUM: ["medium", "moderate", "risky", "elevated"],
        RiskSeverity.LOW: ["low", "minor", "safe"],
    }

    # Lighting keywords
    LIGHTING_KEYWORDS = {
        LightingCondition.DAY: [
            "day", "daytime", "bright", "sunny", "noon", "afternoon", "morning"
        ],
        LightingCondition.DUSK: ["dusk", "twilight", "evening", "sunset", "dim"],
        LightingCondition.NIGHT: ["night", "nighttime", "dark", "low light", "after dark"],
    }

    # Zone keywords
    ZONE_KEYWORDS = {
        "crosswalk": ["crosswalk", "crossing", "pedestrian crossing", "zebra"],
        "ego_lane": ["ego lane", "vehicle lane", "driving lane", "traffic lane"],
        "intersection": ["intersection", "junction", "crossing"],
        "bike_lane": ["bike lane", "cycle lane", "bicycle lane"],
    }

    # TTC/time keywords
    TTC_PATTERNS = [
        r"(?:within|under|less than|below)\s*(\d+(?:\.\d+)?)\s*seconds?",
        r"(?:ttc|time.to.collision|time to collision)\s*(?:of|is|:)?\s*(\d+(?:\.\d+)?)\s*seconds?",
        r"(\d+(?:\.\d+)?)\s*seconds?\s*(?:ttc|time.to.collision)",
    ]

    def __init__(self, confidence_threshold: float = 0.7):
        self.confidence_threshold = confidence_threshold

    def parse(self, query: str) -> ParsedQuery:
        """
        Parse natural language query into structured filters.

        Args:
            query: Raw natural language query

        Returns:
            ParsedQuery with filters and cleaned text for semantic search
        """
        query_lower = query.lower().strip()

        # Extract filters with correct field names for QueryFilter model
        filters = {}
        confidence = 1.0
        ambiguous = False

        # 1. VRU Class
        vru_class = self._extract_vru_class(query_lower)
        if vru_class:
            filters["vru_class"] = vru_class
        elif self._has_vru_keywords(query_lower):
            ambiguous = True
            confidence *= 0.8

        # 2. Severity
        severity = self._extract_severity(query_lower)
        if severity:
            filters["severity"] = severity

        # 3. Lighting
        lighting = self._extract_lighting(query_lower)
        if lighting:
            filters["lighting"] = lighting

        # 4. Zone
        zone = self._extract_zone(query_lower)
        if zone:
            filters["zone"] = zone

        # 5. TTC (max_ttc_sec)
        max_ttc = self._extract_ttc(query_lower)
        if max_ttc is not None:
            filters["max_ttc_sec"] = max_ttc

        # 6. Camera ID
        camera_id = self._extract_camera_id(query)
        if camera_id:
            filters["camera_id"] = camera_id

        # 7. Time range - extract date references
        # Not implemented in this version

        # Clean text for semantic search (remove filter-like phrases)
        text_query = self._clean_text_for_search(query_lower, filters)

        # Validate filters
        try:
            query_filter = QueryFilter(**filters)
            filters = query_filter.to_mongo_filter()
        except Exception:
            # Invalid filter - fallback to unfiltered
            filters = {}
            confidence = 0.5
            ambiguous = True

        return ParsedQuery(
            original_query=query,
            text_query=text_query,
            filters=filters,
            confidence=confidence,
            is_ambiguous=ambiguous,
        )

    def _extract_vru_class(self, query: str) -> str | None:
        """Extract VRU class from query."""
        for vru_class, keywords in self.VRU_KEYWORDS.items():
            for kw in keywords:
                if kw in query:
                    return vru_class
        return None

    def _has_vru_keywords(self, query: str) -> bool:
        """Check if query mentions any VRU-related terms."""
        all_keywords = []
        for keywords in self.VRU_KEYWORDS.values():
            all_keywords.extend(keywords)
        return any(kw in query for kw in all_keywords)

    def _extract_severity(self, query: str) -> RiskSeverity | None:
        """Extract severity from query."""
        for severity, keywords in self.SEVERITY_KEYWORDS.items():
            for kw in keywords:
                if kw in query:
                    return severity
        return None

    def _extract_lighting(self, query: str) -> LightingCondition | None:
        """Extract lighting condition from query."""
        for lighting, keywords in self.LIGHTING_KEYWORDS.items():
            for kw in keywords:
                if kw in query:
                    return lighting
        return None

    def _extract_zone(self, query: str) -> str | None:
        """Extract danger zone from query."""
        for zone, keywords in self.ZONE_KEYWORDS.items():
            for kw in keywords:
                if kw in query:
                    return zone
        return None

    def _extract_ttc(self, query: str) -> float | None:
        """Extract TTC threshold from query."""
        for pattern in self.TTC_PATTERNS:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                try:
                    return float(match.group(1))
                except (ValueError, IndexError):
                    continue
        return None

    def _extract_camera_id(self, query: str) -> str | None:
        """Extract camera ID from query."""
        # Pattern: cam_01, camera_01, cam 1, etc.
        patterns = [
            r"\b(cam_\d+)\b",
            r"\b(camera_\d+)\b",
            r"\bcam\s+(\d+)\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                return match.group(1) if "_" in pattern else f"cam_{match.group(1)}"
        return None

    def _clean_text_for_search(self, query: str, filters: dict) -> str:
        """Remove filter keywords from query for cleaner semantic search."""
        text = query

        # TTC phrases
        for pattern in self.TTC_PATTERNS:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE)

        # Camera ID
        text = re.sub(r"\b(cam_\d+|camera_\d+|cam\s+\d+)\b", "", text, flags=re.IGNORECASE)

        # Normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # If text is too short after cleaning, use original
        if len(text.split()) < 3:
            return query

        return text


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def parse_query(query: str, confidence_threshold: float = 0.7) -> ParsedQuery:
    """
    Convenience function to parse a query.

    Args:
        query: Natural language query string
        confidence_threshold: Threshold for considering parse ambiguous

    Returns:
        ParsedQuery with structured filters
    """
    parser = QueryParser(confidence_threshold=confidence_threshold)
    return parser.parse(query)


def build_hybrid_filter(
    mongo_filter: dict[str, Any] | None,
    qdrant_filter: dict[str, Any] | None,
    vector_backend: str,
) -> dict[str, Any] | None:
    """Build appropriate filter for the vector backend."""
    if vector_backend.lower() == "atlas":
        return mongo_filter
    elif vector_backend.lower() == "qdrant":
        return qdrant_filter
    return None


if __name__ == "__main__":
    """Test query parser."""
    test_queries = [
        "Show me critical near-miss incidents with pedestrians at crosswalks",
        "Find high severity bicycle incidents at night with TTC under 2 seconds",
        "List motorcycle near-misses in the ego lane during day time",
        "What are the most dangerous incidents for cyclists at intersections?",
        "Show critical incidents with TTC less than 1.5 seconds for pedestrians",
        "Find all incidents from cam_01 with high risk last week",
        "Near miss incidents involving two wheelers at dusk",
    ]

    parser = QueryParser()
    for q in test_queries:
        result = parser.parse(q)
        print(f"\nQuery: {q}")
        print(f"  Text: {result.text_query}")
        print(f"  Filters: {result.filters}")
        print(f"  Confidence: {result.confidence:.2f}")
        print(f"  Ambiguous: {result.is_ambiguous}")

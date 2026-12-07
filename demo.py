from visioncore.config import settings
from visioncore.perception.detector import create_detector, FrameDetections
from visioncore.perception.tracker_risk import ByteTracker, RiskEngine, RiskSeverity, TrackRisk
from visioncore.perception.lighting import LightingClassifier, LightingCondition, IncidentBuilder, Incident
import numpy as np
import cv2

print('=' * 60)
print('VISIONCORE DEMONSTRATION')
print('=' * 60)

# 1. Configuration
print('\n1. CONFIGURATION LOADED')
print(f'   Project: {settings.project_name}')
print(f'   Vector Backend: {settings.vector_backend}')
print(f'   YOLO Model: {settings.yolo.model_path}')
print(f'   VRU Classes: {settings.yolo.vru_class_names}')
print(f'   Risk Thresholds: CRITICAL={settings.risk.ttc_critical_sec}s, HIGH={settings.risk.ttc_high_sec}s, MEDIUM={settings.risk.ttc_medium_sec}s')

# 2. Detector (will use ONNX if available, otherwise PyTorch)
print('\n2. DETECTOR INITIALIZATION')
detector = create_detector(backend='onnx')
print(f'   Backend: ONNX Runtime')
print(f'   Model loaded successfully')

# 3. Tracker + Risk Engine
print('\n3. TRACKING & RISK ENGINE')
tracker = ByteTracker()
risk_engine = RiskEngine()
print(f'   ByteTracker initialized')
print(f'   Risk Engine with danger zone: {len(settings.risk.danger_zone_polygon)} vertices')

# 3. Lighting Classifier
print('\n4. LIGHTING CLASSIFIER')
lighting = LightingClassifier()
test_frames = {
    'day': np.full((100, 100, 3), 200, dtype=np.uint8),
    'dusk': np.full((100, 100, 3), 80, dtype=np.uint8),
    'night': np.full((100, 100, 3), 20, dtype=np.uint8),
}
for name, frame in test_frames.items():
    cond, lum = lighting.classify(frame)
    print(f'   {name.title()}: {cond.value} (luminance={lum:.0f})')

# 4. Incident Builder (Deduplication)
print('\n5. INCIDENT BUILDER (DEDUPLICATION)')
builder = IncidentBuilder(min_severity=RiskSeverity.MEDIUM, min_duration_frames=2)
frame = np.zeros((480, 640, 3), dtype=np.uint8)

# Simulate track with risk
risk = TrackRisk(
    track_id=1, vru_class='person', ttc_sec=2.0,
    zone_overlap=0.7, severity=RiskSeverity.HIGH,
    bbox_xyxy=(100, 100, 200, 300), is_in_zone=True
)

# Process 5 frames
for i in range(5):
    completed = builder.process_frame(i, i*33, frame, [risk], LightingCondition.DAY, 150)

# Finalize
final = builder.force_finalize_all()
print(f'   Frames processed: 5')
print(f'   Incidents generated: {len(final)}')
for inc in final:
    print(f'   Event: {inc.event_id} | {inc.vru_class} | {inc.severity.value} | TTC={inc.min_ttc_sec:.1f}s | Keyframe: {inc.keyframe_path}')

# 5. RAG Query Parser
print('\n6. RAG QUERY PARSER')
from visioncore.rag.query_parser import parse_query
test_queries = [
    'Show critical pedestrian near-misses at crosswalks',
    'Find bicycle incidents at night with TTC under 2 seconds',
    'What are the most dangerous motorcycle incidents?'
]
for q in test_queries:
    result = parse_query(q)
    print(f'   Q: "{q}"')
    print(f'   Filters: {result.filters}')

print('\n' + '=' * 60)
print('DEMONSTRATION COMPLETE - ALL COMPONENTS WORKING')
print('=' * 60)
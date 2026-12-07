"""
Grounded Generator with Versioned Prompts and Citation Verifier for VisionCore RAG.

Enforces strict JSON output with citations and deterministic post-processing.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from visioncore.config import settings
from visioncore.rag.retriever import RetrievalResult

# ==============================================================================
# PROMPT MANAGEMENT
# ==============================================================================

class PromptVersion(BaseModel):
    """Versioned prompt with hash for reproducibility."""
    version: str
    hash: str
    system_prompt: str
    user_prompt_template: str
    created_at: datetime = Field(default_factory=datetime.now)


class PromptManager:
    """Manage versioned prompts stored in git-tracked files."""

    def __init__(self, prompts_dir: str | Path = "visioncore/rag/prompts"):
        self.prompts_dir = Path(prompts_dir)
        self.prompts_dir.mkdir(parents=True, exist_ok=True)
        self._current_version: str | None = None
        self._prompt: PromptVersion | None = None
        self._ensure_default_prompts()

    def _ensure_default_prompts(self) -> None:
        """Create default prompt files if they don't exist."""
        default_prompt_file = self.prompts_dir / "default_v1.json"
        if not default_prompt_file.exists():
            self._create_default_prompt(default_prompt_file)

    def _create_default_prompt(self, file_path: Path) -> None:
        """Create the default system prompt for VisionCore."""
        system_prompt = """You are a VisionCore Safety Analyst AI. Your role is to answer natural-language safety queries using ONLY the provided incident context.

STRICT RULES:
1. Answer MUST be grounded in the provided context - no external knowledge
2. Every claim MUST cite incident event_ids from context using [event_id] format
3. If context is insufficient, you MUST abstain (abstained: true)
4. Output MUST be valid JSON matching the exact schema
5. Do not hallucinate incidents not in context
6. Be concise and precise - safety-critical communication style

CONTEXT FORMAT:
Each incident provides: event_id, vru_class, risk severity, TTC, zone overlap, lighting, keyframe path, summary

OUTPUT JSON SCHEMA:
{
  "answer": "string - natural language answer with [event_id] citations",
  "cited_event_ids": ["string - array of event_ids cited in answer"],
  "keyframes": ["string - array of keyframe paths for cited incidents"],
  "abstained": "boolean - true if unable to answer from context",
  "latency_ms": "float - will be filled by system"
}"""

        user_prompt_template = """QUERY: {query}

RETRIEVED INCIDENTS ({count}):
{context}

Based ONLY on the above incidents, answer the query. If the incidents don't contain enough information to answer, set abstained to true."""

        prompt = PromptVersion(
            version="v1",
            hash=hashlib.sha256(system_prompt.encode()).hexdigest()[:16],
            system_prompt=system_prompt,
            user_prompt_template=user_prompt_template,
        )

        with open(file_path, "w") as f:
            json.dump(prompt.model_dump(mode="json"), f, indent=2)

    def load_prompt(self, version: str = "v1") -> PromptVersion:
        """Load prompt by version."""
        file_path = self.prompts_dir / f"default_{version}.json"
        if not file_path.exists():
            raise FileNotFoundError(f"Prompt version {version} not found at {file_path}")

        with open(file_path) as f:
            data = json.load(f)
        return PromptVersion(**data)

    def get_active_prompt(self) -> PromptVersion:
        """Get currently active prompt (loads default v1)."""
        if self._prompt is None:
            self._prompt = self.load_prompt("v1")
        return self._prompt


# ==============================================================================
# GENERATOR OUTPUT MODEL
# ==============================================================================

class RAGResponse(BaseModel):
    """Strict JSON response from generator."""
    answer: str = Field(min_length=1)
    cited_event_ids: list[str] = Field(default_factory=list)
    keyframes: list[str] = Field(default_factory=list)
    abstained: bool = False
    latency_ms: float = 0.0

    @field_validator("cited_event_ids", mode="before")
    @classmethod
    def validate_cited_ids(cls, v: list[str]) -> list[str]:
        # Ensure unique
        return list(dict.fromkeys(v))


# ==============================================================================
# CITATION VERIFIER
# ==============================================================================

class CitationVerifier:
    """
    Deterministic post-processor for citation verification.

    - Strips/flags any event_id not present in retrieved context
    - Forces abstained=true when retrieval returns zero relevant incidents
    - Verifies keyframe paths exist
    """

    def __init__(
        self,
        allow_unknown_citations: bool = False,
        strict_mode: bool = True,
    ):
        self.allow_unknown_citations = allow_unknown_citations
        self.strict_mode = strict_mode

    def verify(
        self,
        response: RAGResponse,
        retrieval_results: RetrievalResult,
    ) -> RAGResponse:
        """
        Verify and correct citations in response.

        Args:
            response: Raw generator response
            retrieval_results: Retrieved documents for verification

        Returns:
            Corrected RAGResponse
        """
        # Get valid event_ids from retrieval
        valid_event_ids = {r.event_id for r in retrieval_results.results}
        valid_keyframes = {r.document.evidence.keyframe_path for r in retrieval_results.results if r.document.evidence.keyframe_path}

        # Check abstention conditions
        if not retrieval_results.results:
            return RAGResponse(
                answer="No relevant incidents found in the knowledge base to answer this query.",
                cited_event_ids=[],
                keyframes=[],
                abstained=True,
                latency_ms=response.latency_ms,
            )

        # Verify cited_event_ids
        corrected_citations = []
        unknown_citations = []

        for cited_id in response.cited_event_ids:
            if cited_id in valid_event_ids:
                corrected_citations.append(cited_id)
            else:
                unknown_citations.append(cited_id)

        if unknown_citations and self.strict_mode:
            # In strict mode, flag unknown citations
            corrected_answer = response.answer
            for unk in unknown_citations:
                corrected_answer = corrected_answer.replace(
                    f"[{unk}]",
                    f"[{unk} - NOT IN CONTEXT]"
                )
            response = response.model_copy(update={
                "answer": corrected_answer,
                "cited_event_ids": corrected_citations,
            })

        elif unknown_citations:
            # Non-strict: just remove unknown
            response = response.model_copy(update={
                "cited_event_ids": corrected_citations,
            })

        # Verify keyframes
        corrected_keyframes = []
        for kf in response.keyframes:
            if kf in valid_keyframes:
                corrected_keyframes.append(kf)

        response = response.model_copy(update={
            "keyframes": corrected_keyframes,
        })

        # If all citations removed and strict mode, force abstention
        if self.strict_mode and not corrected_citations and not retrieval_results.results:
            return RAGResponse(
                answer="Unable to verify any citations from retrieved context. Answer withheld.",
                cited_event_ids=[],
                keyframes=[],
                abstained=True,
                latency_ms=response.latency_ms,
            )

        return response


# ==============================================================================
# LLM CLIENT ABSTRACTION
# ==============================================================================

class LLMClient:
    """Abstract LLM client supporting Ollama and OpenAI-compatible APIs."""

    def __init__(self):
        self.provider = settings.llm.provider
        self.temperature = settings.llm.ollama_temperature if self.provider == "ollama" else settings.llm.openai_temperature

        if self.provider == "ollama":
            import ollama
            self.client = ollama.AsyncClient(host=settings.llm.ollama_base_url)
            self.model = settings.llm.ollama_model
        else:
            from openai import AsyncOpenAI
            self.client = AsyncOpenAI(
                api_key=settings.llm.openai_api_key,
                base_url=settings.llm.openai_base_url,
            )
            self.model = settings.llm.openai_model

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: dict | None = None,
    ) -> str:
        """Generate response from LLM."""
        if self.provider == "ollama":
            return await self._generate_ollama(system_prompt, user_prompt, response_format)
        else:
            return await self._generate_openai(system_prompt, user_prompt, response_format)

    async def _generate_ollama(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: dict | None = None,
    ) -> str:
        """Generate using Ollama."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        format_opt = "json" if response_format else None

        response = await self.client.chat(
            model=self.model,
            messages=messages,
            options={
                "temperature": self.temperature,
            },
            format=format_opt,
        )
        return response["message"]["content"]

    async def _generate_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: dict | None = None,
    ) -> str:
        """Generate using OpenAI-compatible API."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if response_format:
            kwargs["response_format"] = {"type": "json_object"}

        response = await self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content


# ==============================================================================
# GROUNDED GENERATOR
# ==============================================================================

class GroundedGenerator:
    """
    Grounded answer generator with citation enforcement and verification.

    Pipeline:
    1. Format retrieval context
    2. Generate answer with strict JSON + citations
    3. Verify citations against retrieval context
    4. Return verified response
    """

    def __init__(
        self,
        prompt_version: str = "v1",
        strict_verification: bool = True,
    ):
        self.prompt_manager = PromptManager()
        self.prompt = self.prompt_manager.load_prompt(prompt_version)
        self.llm_client = LLMClient()
        self.verifier = CitationVerifier(strict_mode=strict_verification)

    def _format_context(self, results: RetrievalResult) -> str:
        """Format retrieved incidents for prompt context."""
        lines = []
        for i, r in enumerate(results.results, 1):
            doc = r.document
            line = (
                f"{i}. [{doc.event_id}] {doc.vru_class} - "
                f"Severity: {doc.risk.severity}, "
                f"TTC: {doc.risk.min_ttc_sec:.1f}s if doc.risk.min_ttc_sec else 'N/A', "
                f"Zone: {doc.risk.zone_overlap:.0%}, "
                f"Lighting: {doc.environment.lighting}, "
                f"Keyframe: {doc.evidence.keyframe_path}, "
                f"Summary: {doc.summary_text}"
            )
            lines.append(line)
        return "\n".join(lines)

    def _extract_event_ids_from_answer(self, answer: str) -> list[str]:
        """Extract [event_id] citations from answer text."""
        pattern = r'\[([a-f0-9]{8,12})\]'
        return re.findall(pattern, answer)

    async def generate(
        self,
        query: str,
        retrieval_results: RetrievalResult,
    ) -> RAGResponse:
        """
        Generate grounded answer from query and retrieval results.

        Args:
            query: Original user query
            retrieval_results: Retrieved and ranked incidents

        Returns:
            Verified RAGResponse
        """
        start_time = datetime.now()

        # Check for abstention
        if not retrieval_results.results:
            return RAGResponse(
                answer="No relevant incidents found in the knowledge base to answer this query.",
                cited_event_ids=[],
                keyframes=[],
                abstained=True,
                latency_ms=0.0,
            )

        # Format context
        context = self._format_context(retrieval_results)
        user_prompt = self.prompt.user_prompt_template.format(
            query=query,
            count=len(retrieval_results.results),
            context=context,
        )

        # Generate with strict JSON output
        response_format = {"type": "json_object"}

        try:
            raw_output = await self.llm_client.generate(
                system_prompt=self.prompt.system_prompt,
                user_prompt=user_prompt,
                response_format=response_format,
            )

            # Parse JSON
            parsed = json.loads(raw_output)

            # Extract citations from answer if not provided
            cited_ids = parsed.get("cited_event_ids", [])
            if not cited_ids:
                cited_ids = self._extract_event_ids_from_answer(parsed.get("answer", ""))

            # Get keyframes for cited events
            keyframes = []
            for r in retrieval_results.results:
                if r.event_id in cited_ids and r.document.evidence.keyframe_path:
                    keyframes.append(r.document.evidence.keyframe_path)

            # Build response
            latency_ms = (datetime.now() - start_time).total_seconds() * 1000

            response = RAGResponse(
                answer=parsed.get("answer", "No answer generated"),
                cited_event_ids=cited_ids,
                keyframes=keyframes,
                abstained=parsed.get("abstained", False),
                latency_ms=latency_ms,
            )

        except Exception as e:
            # Fallback on generation failure
            latency_ms = (datetime.now() - start_time).total_seconds() * 1000
            response = RAGResponse(
                answer=f"Generation error: {str(e)}. Retrieved {len(retrieval_results.results)} relevant incidents.",
                cited_event_ids=[],
                keyframes=[],
                abstained=True,
                latency_ms=latency_ms,
            )

        # Verify citations
        verified = self.verifier.verify(response, retrieval_results)
        return verified


# ==============================================================================
# CONVENIENCE FUNCTION
# ==============================================================================

async def generate_answer(
    query: str,
    retrieval_results: RetrievalResult,
    prompt_version: str = "v1",
    strict: bool = True,
) -> RAGResponse:
    """
    Convenience function for one-off answer generation.

    Args:
        query: User query
        retrieval_results: Retrieved incidents
        prompt_version: Prompt version to use
        strict: Enable strict verification

    Returns:
        Verified RAGResponse
    """
    generator = GroundedGenerator(prompt_version=prompt_version, strict_verification=strict)
    return await generator.generate(query, retrieval_results)


if __name__ == "__main__":
    """Test generator."""
    async def test():
        from visioncore.rag.retriever import RetrievalResult, VectorSearchResult
        from visioncore.storage.schemas import (
            EnvironmentMeta,
            EvidenceArtifact,
            IncidentDocument,
            LightingCondition,
            RiskMetrics,
            RiskSeverity,
        )

        # Create mock results
        mock_incidents = [
            IncidentDocument(
                event_id="abc123",
                timestamp_utc=datetime.now(),
                camera_id="cam_01",
                vru_class="person",
                risk=RiskMetrics(severity=RiskSeverity.HIGH, min_ttc_sec=2.5, zone_overlap=0.7, track_id=1),
                environment=EnvironmentMeta(lighting=LightingCondition.DAY),
                evidence=EvidenceArtifact(keyframe_path="artifacts/keyframes/abc123.jpg"),
                duration_frames=100,
                start_time_ms=0,
                end_time_ms=3333,
                summary_text="Pedestrian near-miss at crosswalk",
            ),
            IncidentDocument(
                event_id="def456",
                timestamp_utc=datetime.now(),
                camera_id="cam_01",
                vru_class="bicycle",
                risk=RiskMetrics(severity=RiskSeverity.CRITICAL, min_ttc_sec=1.2, zone_overlap=0.9, track_id=2),
                environment=EnvironmentMeta(lighting=LightingCondition.NIGHT),
                evidence=EvidenceArtifact(keyframe_path="artifacts/keyframes/def456.jpg"),
                duration_frames=50,
                start_time_ms=0,
                end_time_ms=1666,
                summary_text="Cyclist critical near-miss at intersection",
            ),
        ]

        results = RetrievalResult(
            query="Show me high severity near-misses",
            text_query="high severity near-misses",
            filters={},
            mode="hybrid_rerank",
            results=[
                VectorSearchResult(event_id="abc123", score=0.85, document=mock_incidents[0], metadata={}),
                VectorSearchResult(event_id="def456", score=0.92, document=mock_incidents[1], metadata={}),
            ],
            latency_ms=150.0,
            total_candidates=2,
            retrieval_metadata={},
        )

        generator = GroundedGenerator()
        response = await generator.generate("Show me high severity near-misses", results)
        print(f"Answer: {response.answer}")
        print(f"Citations: {response.cited_event_ids}")
        print(f"Keyframes: {response.keyframes}")
        print(f"Abstained: {response.abstained}")
        print(f"Latency: {response.latency_ms:.1f}ms")

    import asyncio
    asyncio.run(test())

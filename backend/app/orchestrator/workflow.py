
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.models.claim import Claim
from app.models.evidence import Evidence
from app.services.claim_loader import (
    LoadedClaim,
    find_claim,
    load_claim_file
)
from app.services.consistency_checker import check_consistency
from app.services.evidence_store import (
    add_many,
    create_evidence_store,
    export_evidence_store
)
from app.services.fraud_analyzer import analyze_fraud_signals


logger = logging.getLogger(__name__)


class WorkflowOrchestrator:

    def __init__(
        self,
        image_agent: Any = None,
        pdf_agent: Any = None,
        form_agent: Any = None
    ):

        self.image_agent = image_agent
        self.pdf_agent = pdf_agent
        self.form_agent = form_agent

    # --------------------------------------------------
    # Register agents later
    # --------------------------------------------------

    def register_pdf_agent(self, agent: Any):

        self.pdf_agent = agent

    def register_form_agent(self, agent: Any):

        self.form_agent = agent

    def register_image_agent(self, agent: Any):

        self.image_agent = agent

    # --------------------------------------------------
    # Claim declaration evidence
    # --------------------------------------------------

    @staticmethod
    def create_claim_evidences(
        claim: Claim
    ) -> list[Evidence]:

        fields = [
            (
                "incident-date",
                "incident_date",
                claim.incident.date.isoformat(),
                f"Declared incident date: {claim.incident.date.isoformat()}."
            ),
            (
                "incident-location",
                "incident_location",
                claim.incident.location,
                f"Declared incident location: {claim.incident.location}."
            ),
            (
                "incident-description",
                "incident_description",
                claim.incident.description,
                f"Declared incident description: {claim.incident.description}."
            ),
            (
                "estimated-amount",
                "estimated_amount_eur",
                claim.incident.estimated_amount_eur,
                f"Declared estimated amount: {claim.incident.estimated_amount_eur} EUR."
            ),
            (
                "policy-id",
                "policy_id",
                claim.policy.policy_id,
                f"Declared policy ID: {claim.policy.policy_id}."
            ),
            (
                "policy-coverage",
                "declared_coverage",
                claim.policy.coverage,
                f"Declared coverage: {claim.policy.coverage}."
            ),
            (
                "deductible",
                "deductible_eur",
                claim.policy.deductible_eur,
                f"Declared deductible: {claim.policy.deductible_eur} EUR."
            )
        ]

        evidences = []

        for slug, key, value, description in fields:

            evidence = Evidence(
                evidence_id=f"ev-form-{slug}",
                source_type="form",
                source_ref=f"claim.json#/{key}",
                claim=description,
                confidence=1.0,
                attributes={
                    key: value,
                    "origin": "claim_declaration"
                }
            )

            evidences.append(evidence)

        return evidences

    # --------------------------------------------------
    # Normalize agent output
    # --------------------------------------------------

    @staticmethod
    def normalize_agent_result(
        raw: Any,
        expected_agent: str
    ):

        if raw is None:

            return (
                [],
                [f"{expected_agent} is not configured."],
                {
                    "agent": expected_agent,
                    "status": "not_configured",
                    "needs_human_review": True
                }
            )

        if hasattr(raw, "to_dict"):
            raw = raw.to_dict()

        if not isinstance(raw, dict):

            return (
                [],
                [f"Invalid response from {expected_agent}."],
                {
                    "agent": expected_agent,
                    "status": "error",
                    "needs_human_review": True
                }
            )

        evidences = []
        errors = []

        for item in raw.get("evidences", []):

            try:

                evidence = (
                    item
                    if isinstance(item, Evidence)
                    else Evidence.model_validate(item)
                )

                evidences.append(evidence)

            except Exception as exc:

                errors.append(
                    f"Invalid evidence from {expected_agent}: {exc}"
                )

        for error in raw.get("errors", []):

            if isinstance(error, dict):

                message = (
                    error.get("message")
                    or error.get("code")
                    or str(error)
                )

            else:
                message = str(error)

            errors.append(message)

        status = raw.get("status", "success")

        report = {
            "agent": raw.get("agent", expected_agent),
            "status": status,
            "needs_human_review": bool(
                raw.get("needs_human_review", False)
            )
        }

        # Preserve useful Image Agent diagnostics.

        if "analyses" in raw:
            report["analyses"] = raw["analyses"]

        return evidences, errors, report

    # --------------------------------------------------
    # Image Agent
    # --------------------------------------------------

    def execute_image_agent(
        self,
        claim: Claim,
        claim_dir: Path
    ):

        try:

            agent = self.image_agent

            if agent is None:

                from app.agents.image_agent import ImageAgent

                agent = ImageAgent()

            raw = agent.analyze_claim(
                claim,
                claim_dir
            )

            return self.normalize_agent_result(
                raw,
                "image_agent"
            )

        except Exception as exc:

            logger.exception("Image Agent execution failed")

            return (
                [],
                [
                    f"Image Agent failed: {type(exc).__name__}"
                ],
                {
                    "agent": "image_agent",
                    "status": "error",
                    "needs_human_review": True
                }
            )

    # --------------------------------------------------
    # PDF / Form Agent integration
    # --------------------------------------------------

    def execute_optional_agent(
        self,
        agent: Any,
        claim: Claim,
        claim_dir: Path,
        agent_name: str,
        attachment_type: str
    ):

        if agent is None:

            return (
                [],
                [
                    f"{agent_name} is not configured yet."
                ],
                {
                    "agent": agent_name,
                    "status": "not_configured",
                    "needs_human_review": True
                }
            )

        try:

            if hasattr(agent, "analyze_claim"):

                raw = agent.analyze_claim(
                    claim,
                    claim_dir
                )

            elif hasattr(agent, "analyze"):

                paths = [
                    claim_dir / attachment.path
                    for attachment in claim.attachments
                    if attachment.type == attachment_type
                ]

                raw = agent.analyze(paths)

            else:

                raise TypeError(
                    f"{agent_name} must implement "
                    "analyze_claim() or analyze()."
                )

            return self.normalize_agent_result(
                raw,
                agent_name
            )

        except Exception as exc:

            logger.exception(
                "%s execution failed",
                agent_name
            )

            return (
                [],
                [
                    f"{agent_name} failed: {type(exc).__name__}"
                ],
                {
                    "agent": agent_name,
                    "status": "error",
                    "needs_human_review": True
                }
            )

    # --------------------------------------------------
    # Main workflow
    # --------------------------------------------------

    def run_loaded(
        self,
        loaded: LoadedClaim
    ) -> dict:

        claim = loaded.claim

        store = create_evidence_store(
            claim.claim_id
        )

        all_errors = []
        agent_reports = []

        # 1. Collect declared claim fields.

        claim_evidences = self.create_claim_evidences(
            claim
        )

        all_errors.extend(
            add_many(store, claim_evidences)
        )

        # 2. Dispatch images to Image Agent.

        image_attachments = [
            item
            for item in claim.attachments
            if item.type == "image"
        ]

        if image_attachments:

            evidences, errors, report = (
                self.execute_image_agent(
                    claim,
                    loaded.claim_dir
                )
            )

            all_errors.extend(errors)

            all_errors.extend(
                add_many(store, evidences)
            )

            agent_reports.append(report)

        # 3. Dispatch PDFs to PDF Agent.

        pdf_attachments = [
            item
            for item in claim.attachments
            if item.type == "pdf"
        ]

        if pdf_attachments:

            evidences, errors, report = (
                self.execute_optional_agent(
                    self.pdf_agent,
                    claim,
                    loaded.claim_dir,
                    "pdf_agent",
                    "pdf"
                )
            )

            all_errors.extend(errors)

            all_errors.extend(
                add_many(store, evidences)
            )

            agent_reports.append(report)

        # 4. Dispatch PDF documents to Form Agent.
        # Form Agent extracts structured fields from documents.
        # It does not introduce a third attachment type.

        if pdf_attachments and self.form_agent is not None:

            evidences, errors, report = (
                self.execute_optional_agent(
                    self.form_agent,
                    claim,
                    loaded.claim_dir,
                    "form_agent",
                    "pdf"
                )
            )

            all_errors.extend(errors)

            all_errors.extend(
                add_many(store, evidences)
            )

            agent_reports.append(report)

        # 5. Consistency analysis.

        store.consistency = check_consistency(
            claim,
            store
        )

        # 6. Fraud risk triage.

        store.fraud = analyze_fraud_signals(
            claim,
            store
        )

        # 7. Human review.

        review_reasons = []

        if store.consistency.status != "consistent":

            review_reasons.append(
                "Claim consistency could not be fully confirmed."
            )

        if store.fraud.score >= 0.30:

            review_reasons.append(
                "Fraud triage score reached the review threshold."
            )

        if any(
            report.get("needs_human_review", False)
            for report in agent_reports
        ):

            review_reasons.append(
                "A specialized agent requested human review."
            )

        if all_errors:

            review_reasons.append(
                "One or more workflow steps were incomplete."
            )

        # 8. Final workflow status.

        if (
            store.consistency.status == "inconsistent"
            or store.fraud.score >= 0.30
        ):

            final_status = "needs_human_review"

        elif all_errors or store.consistency.status == "ambiguous":

            final_status = "partial"

        else:

            final_status = "completed"

        # 9. Final Analysis.

        return {
            "claim_id": claim.claim_id,

            "status": final_status,

            "decision": (
                "human_review_required"
                if review_reasons
                else "no_automated_decision"
            ),

            "needs_human_review": bool(
                review_reasons
            ),

            "review_reasons": review_reasons,

            "summary": {
                "attachments_received": len(
                    claim.attachments
                ),

                "evidences_collected": len(
                    store.evidences
                ),

                "consistency_status": (
                    store.consistency.status
                ),

                "fraud_triage_score": (
                    store.fraud.score
                ),

                "fraud_score_is_probability": False
            },

            "agents": agent_reports,

            "errors": all_errors,

            "evidence_store": export_evidence_store(
                store
            ),

            "limitations": [
                "The fraud score is a heuristic triage indicator, not a probability.",
                "No automatic insurance acceptance or rejection is produced.",
                "Declared policy coverage is not independently verified without contract evidence."
            ]
        }

    # --------------------------------------------------
    # Public entry points
    # --------------------------------------------------

    def run_file(
        self,
        claim_file: str | Path
    ) -> dict:

        loaded = load_claim_file(
            claim_file
        )

        return self.run_loaded(loaded)

    def run_claim(
        self,
        claim_id: str
    ) -> dict:

        loaded = find_claim(
            claim_id
        )

        return self.run_loaded(loaded)

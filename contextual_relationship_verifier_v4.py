from scene_vocabulary import canonical_relation

from contextual_relationship_verifier_v3 import (
    ContextualRelationshipVerifier as VerifierV3,
)

from subject_target_compatibility import (
    SubjectTargetCompatibility,
)

from action_relationship_disambiguation import (
    evaluate_action_relationship,
)

from semantic_relationship_geometry import (
    relationship_geometry,
)


class ContextualRelationshipVerifier(VerifierV3):

    def __init__(self, visual_domain=None):

        super().__init__(visual_domain)

        self.compatibility = SubjectTargetCompatibility(
            visual_domain
        )

    def verify(
        self,
        requested,
        observed,
        subject,
        target,
        reversed_direction=False,
    ):

        relation = canonical_relation(requested)

        action = evaluate_action_relationship(
            requested,
            observed,
            reversed_direction,
        )

        result = {
            "status": "uncertain",
            "confirmed": False,
            "reason": "insufficient_evidence",
            "predicate_evidence": action,
            "subject_semantics": None,
            "target_semantics": None,
            "geometry": None,
            "component_evidence": None,
            "compatibility_evidence": None,
            "semantic_warnings": [],
            "verifier_version": 4,
        }

        def finish(reason, confirmed=False):

            result["confirmed"] = confirmed

            result["status"] = (
                "confirmed"
                if confirmed
                else "uncertain"
            )

            result["reason"] = reason

            return result

        if not isinstance(subject, dict):
            return finish("invalid_subject")

        if not isinstance(target, dict):
            return finish("invalid_target")

        subject_id = subject.get("object_id")
        target_id = target.get("object_id")

        if (
            subject_id is not None
            and target_id is not None
            and subject_id == target_id
        ):
            return finish("same_object_instance")

        if reversed_direction:

            return finish(
                action["reason"],
                action["confirmed"],
            )

        # Containment requires additional contextual
        # evidence even when predicates match.

        if relation == "inside":

            if (
                not action["confirmed"]
                and action["reason"]
                != "containment_requires_context"
            ):
                return finish(action["reason"])

            compatibility = self.compatibility.evaluate(
                subject,
                target,
            )

            result["compatibility_evidence"] = (
                compatibility
            )

            result["subject_semantics"] = (
                compatibility["subject_semantics"]
            )

            result["target_semantics"] = (
                self.compatibility.semantic.resolve(
                    target
                )
            )

            result["geometry"] = (
                compatibility["geometry"]
            )

            result["component_evidence"] = (
                compatibility["component_evidence"]
            )

            if not compatibility["compatible"]:

                return finish(
                    compatibility["reason"]
                )

            return finish(
                "compatible_contextual_containment",
                True,
            )

        # Distinct actions must not be treated
        # as interchangeable.

        if not action["confirmed"]:
            return finish(action["reason"])

        subject_info = (
            self.compatibility.semantic.resolve(
                subject
            )
        )

        target_info = (
            self.compatibility.semantic.resolve(
                target
            )
        )

        result["subject_semantics"] = subject_info
        result["target_semantics"] = target_info

        if (
            subject_info["suspicious_synsets"]
            or target_info["suspicious_synsets"]
        ):
            return finish(
                "suspicious_semantic_annotations"
            )

        # Preserve V3's contextual protections
        # for surface relationships.

        if relation == "on":

            effective_observed = observed

            if canonical_relation(observed) == "riding":
                effective_observed = "on"

            previous = super().verify(
                requested,
                effective_observed,
                subject,
                target,
                reversed_direction=False,
            )

            previous["predicate_evidence"] = action
            previous["compatibility_evidence"] = None
            previous["verifier_version"] = 4

            return previous

        geometry = relationship_geometry(
            subject.get("bbox"),
            target.get("bbox"),
        )

        result["geometry"] = geometry

        if (
            geometry["available"]
            and geometry["iou"] >= 0.999999
        ):
            return finish(
                "indistinguishable_spatial_instances"
            )

        return finish(
            action["reason"],
            True,
        )

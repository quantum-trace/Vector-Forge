from contextual_relationship_verifier_v4 import (
    ContextualRelationshipVerifier as VerifierV4,
)

from contextual_semantic_recovery import (
    recover_semantic_object,
)

from scene_vocabulary import canonical_relation


from semantic_object_resolver import SemanticObjectResolver


class ContextualRelationshipVerifier(VerifierV4):

    def __init__(self, visual_domain=None):

        super().__init__(visual_domain)

        self.reverse_semantic_resolver = (
            SemanticObjectResolver(visual_domain)
        )


    def verify(
        self,
        requested,
        observed,
        subject,
        target,
        reversed_direction=False,
    ):

        from spatial_geometry_evidence import (
            evaluate_spatial_geometry,
        )

        result = self._verify_contextual(
            requested,
            observed,
            subject,
            target,
            reversed_direction=reversed_direction,
        )

        result["spatial_evidence"] = None

        if not result["confirmed"]:
            return result

        if not isinstance(subject, dict):
            return result

        if not isinstance(target, dict):
            return result

        evidence = evaluate_spatial_geometry(
            requested,
            subject.get("bbox"),
            target.get("bbox"),
        )

        result["spatial_evidence"] = evidence

        if evidence["status"] == "contradicted":

            result["confirmed"] = False

            result["status"] = "uncertain"

            result["reason"] = (
                "contradictory_spatial_geometry"
            )

        elif evidence["reason"] == (
            "indistinguishable_boxes"
        ):

            result["confirmed"] = False

            result["status"] = "uncertain"

            result["reason"] = (
                "indistinguishable_spatial_instances"
            )

        return result

    def _verify_contextual(
        self,
        requested,
        observed,
        subject,
        target,
        reversed_direction=False,
    ):

        relation = canonical_relation(requested)

        subject_recovery = None
        target_recovery = None

        valid_objects = (
            isinstance(subject, dict)
            and isinstance(target, dict)
        )

        if valid_objects and relation != "inside":

            subject, subject_recovery = (
                recover_semantic_object(subject)
            )

            target, target_recovery = (
                recover_semantic_object(target)
            )

        result = super().verify(
            requested,
            observed,
            subject,
            target,
            reversed_direction=reversed_direction,
        )

        result["verifier_version"] = 5

        result["semantic_recovery"] = {
            "subject": subject_recovery,
            "target": target_recovery,
        }

        # Reverse symmetric/inverse relationships
        # must also pass semantic validation.

        if (
            valid_objects
            and reversed_direction
            and result["confirmed"]
        ):

            subject_info = self.reverse_semantic_resolver.resolve(subject)
            target_info = self.reverse_semantic_resolver.resolve(target)

            result["subject_semantics"] = subject_info
            result["target_semantics"] = target_info

            if (
                subject_info["suspicious_synsets"]
                or target_info["suspicious_synsets"]
            ):

                result["confirmed"] = False
                result["status"] = "uncertain"
                result["reason"] = (
                    "suspicious_semantic_annotations"
                )

        return result

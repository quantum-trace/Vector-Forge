from contextual_relationship_verifier_v2 import (
    ContextualRelationshipVerifier as VerifierV2,
)

from semantic_relationship_evidence import (
    evaluate_predicate,
)

from semantic_relationship_geometry import (
    relationship_geometry,
)

from semantic_component_evidence import (
    inspect_component_relationship,
)


class ContextualRelationshipVerifier(VerifierV2):

    def verify(
        self,
        requested,
        observed,
        subject,
        target,
        reversed_direction=False,
    ):

        predicate = evaluate_predicate(
            requested,
            observed,
            reversed_direction=reversed_direction,
        )

        # Preserve V2 containment safeguards.
        if predicate["requested"] != "on":

            return super().verify(
                requested,
                observed,
                subject,
                target,
                reversed_direction,
            )

        subject_semantics = self.resolver.resolve(
            subject
        )

        target_semantics = self.resolver.resolve(
            target
        )

        geometry = relationship_geometry(
            subject.get("bbox"),
            target.get("bbox"),
        )

        result = {
            "status": predicate["status"],
            "confirmed": predicate["confirmed"],
            "reason": predicate["reason"],
            "predicate_evidence": predicate,
            "subject_semantics": subject_semantics,
            "target_semantics": target_semantics,
            "geometry": geometry,
            "component_evidence": None,
            "semantic_warnings": [],
        }

        def finish(status, reason):

            result["status"] = status

            result["confirmed"] = (
                status == "confirmed"
            )

            result["reason"] = reason

            return result

        if reversed_direction:
            return result

        if not predicate["confirmed"]:
            return result

        subject_caps = set(
            subject_semantics["capabilities"]
        )

        target_caps = set(
            target_semantics["capabilities"]
        )

        subject_prior = set(
            subject_semantics["prior_capabilities"]
        )

        target_prior = set(
            target_semantics["prior_capabilities"]
        )

        # Established anatomical evidence.
        if (
            "body_part" in subject_caps
            and "living_organism" in target_caps
        ):

            return finish(
                "uncertain",
                "possible_body_part_membership",
            )

        # Probable anatomical evidence requires
        # further corroboration.
        if (
            "body_part" in (
                subject_caps | subject_prior
            )
            and "living_organism" in (
                target_caps | target_prior
            )
        ):

            return finish(
                "uncertain",
                "probable_body_part_membership",
            )

        component = inspect_component_relationship(
            subject,
            target,
        )

        result["component_evidence"] = component

        reliable_matches = [
            match
            for match in component.get("matches", [])
            if match.get("source")
            == "compatible_annotations"
        ]

        # Anatomical part-to-part membership.
        if (
            "body_part" in subject_caps
            and "body_part" in target_caps
            and reliable_matches
        ):

            return finish(
                "uncertain",
                "possible_anatomical_component",
            )

        # Structural membership is compatible
        # with general ON relationships.
        if component["possible_component"]:

            result["semantic_warnings"].append(
                "possible_component_membership"
            )

        if reliable_matches:

            result["semantic_warnings"].append(
                "annotation_supported_component"
            )

        # Identical boxes cannot independently
        # establish two distinct spatial instances.
        if (
            geometry["available"]
            and geometry["iou"] >= 0.999999
        ):

            return finish(
                "uncertain",
                "indistinguishable_spatial_instances",
            )

        return result

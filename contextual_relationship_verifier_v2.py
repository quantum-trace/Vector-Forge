from semantic_relationship_evidence import (
    evaluate_predicate,
)

from semantic_relationship_geometry import (
    relationship_geometry,
)

from semantic_object_resolver import (
    SemanticObjectResolver,
)

from semantic_component_evidence import (
    inspect_component_relationship,
)


class ContextualRelationshipVerifier:

    def __init__(self, visual_domain=None):

        self.resolver = SemanticObjectResolver(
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

        predicate = evaluate_predicate(
            requested,
            observed,
            reversed_direction=reversed_direction,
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

        relation = predicate["requested"]

        subject_caps = set(
            subject_semantics["capabilities"]
        )

        target_caps = set(
            target_semantics["capabilities"]
        )

        subject_possible = (
            subject_caps
            | set(
                subject_semantics["possible_capabilities"]
            )
            | set(
                subject_semantics["prior_capabilities"]
            )
        )

        target_possible = (
            target_caps
            | set(
                target_semantics["possible_capabilities"]
            )
            | set(
                target_semantics["prior_capabilities"]
            )
        )

        # Preserve unrelated predicate uncertainty.

        if (
            not predicate["confirmed"]
            and predicate["reason"]
            != "containment_requires_context"
        ):
            return result

        # Investigate anatomical membership.

        if relation in {"inside", "on"}:

            if (
                "body_part" in subject_possible
                and "living_organism" in target_possible
            ):

                return finish(
                    "uncertain",
                    "possible_body_part_membership",
                )

            # Investigate structural membership.

            component = inspect_component_relationship(
                subject,
                target,
            )

            result["component_evidence"] = component

            if component["possible_component"]:

                return finish(
                    "uncertain",
                    "possible_structural_membership",
                )

        # Strict containment verification.

        if relation == "inside":

            if (
                "ambiguous_spatial_region"
                in target_possible
            ):

                return finish(
                    "uncertain",
                    "ambiguous_spatial_region",
                )

            if (
                target_semantics["status"]
                != "classified"
            ):

                return finish(
                    "uncertain",
                    "target_semantics_not_established",
                )

            if "potential_interior" not in target_caps:

                return finish(
                    "uncertain",
                    "interior_not_established",
                )

            if not geometry["available"]:

                return finish(
                    "uncertain",
                    "missing_containment_geometry",
                )

            if (
                geometry["subject_containment"] >= 0.75
                and geometry["subject_center_inside_target"]
                and geometry["subject_target_area_ratio"] < 0.95
            ):

                return finish(
                    "confirmed",
                    "compatible_containment_evidence",
                )

            return finish(
                "uncertain",
                "insufficient_containment_geometry",
            )

        return result

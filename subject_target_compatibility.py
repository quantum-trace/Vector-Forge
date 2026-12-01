from physical_affordance_resolver_v2 import (
    PhysicalAffordanceResolverV2,
    CONTAINMENT_CAPABILITIES,
)

from semantic_object_resolver import (
    SemanticObjectResolver,
)

from semantic_component_evidence import (
    inspect_component_relationship,
)

from semantic_relationship_geometry import (
    relationship_geometry,
)


class SubjectTargetCompatibility:

    def __init__(self, visual_domain=None):

        self.semantic = SemanticObjectResolver(
            visual_domain
        )

        self.affordance = PhysicalAffordanceResolverV2(
            visual_domain
        )

    def evaluate(self, subject, target):

        result = {
            "status": "uncertain",
            "compatible": False,
            "confirmed": False,
            "reason": "insufficient_evidence",
            "subject_semantics": None,
            "target_affordance": None,
            "component_evidence": None,
            "geometry": None,
        }

        if not isinstance(subject, dict):
            result["reason"] = "invalid_subject"
            return result

        if not isinstance(target, dict):
            result["reason"] = "invalid_target"
            return result

        subject_info = self.semantic.resolve(subject)
        target_info = self.semantic.resolve(target)

        affordance = self.affordance.resolve(target)

        result["subject_semantics"] = subject_info
        result["target_affordance"] = affordance

        def finish(reason, compatible=False):

            result["reason"] = reason
            result["compatible"] = compatible

            result["status"] = (
                "compatible"
                if compatible
                else "uncertain"
            )

            return result

        # Reject unreliable semantic promotion.

        if (
            subject_info["suspicious_synsets"]
            or target_info["suspicious_synsets"]
        ):
            return finish(
                "suspicious_semantic_annotations"
            )

        subject_id = subject.get("object_id")
        target_id = target.get("object_id")

        if (
            subject_id is not None
            and target_id is not None
            and subject_id == target_id
        ):
            return finish(
                "same_object_instance"
            )

        if not subject_info["reliable_synsets"]:

            if subject_info["status"] != "classified":
                return finish(
                    "subject_identity_not_established"
                )

        # Target must have an agreed containment
        # capability, not merely a possible one.

        if affordance["status"] not in {
            "supported",
            "probable",
        }:
            return finish(
                "target_affordance_not_established"
            )

        capabilities = (
            set(affordance["supported_capabilities"])
            | set(affordance["probable_capabilities"])
        )

        if not capabilities.intersection(
            CONTAINMENT_CAPABILITIES
        ):
            return finish(
                "containment_capability_missing"
            )

        # Anatomical membership is not ordinary
        # physical containment.

        subject_caps = set(
            subject_info["capabilities"]
        )

        target_caps = set(
            target_info["capabilities"]
        )

        if (
            "body_part" in subject_caps
            and "living_organism" in target_caps
        ):
            return finish(
                "possible_anatomical_membership"
            )

        # Structural components require additional
        # evidence instead of automatic acceptance.

        component = inspect_component_relationship(
            subject,
            target,
        )

        result["component_evidence"] = component

        if component["possible_component"]:
            return finish(
                "possible_structural_membership"
            )

        # Bounding-box geometry provides supporting
        # evidence, not proof of physical containment.

        geometry = relationship_geometry(
            subject.get("bbox"),
            target.get("bbox"),
        )

        result["geometry"] = geometry

        if not geometry["available"]:
            return finish(
                "geometry_unavailable"
            )

        if geometry["iou"] >= 0.999999:
            return finish(
                "indistinguishable_spatial_instances"
            )

        if geometry["subject_target_area_ratio"] >= 0.95:
            return finish(
                "relative_geometry_requires_context"
            )

        if not geometry["subject_center_inside_target"]:
            return finish(
                "subject_center_outside_target"
            )

        if geometry["subject_containment"] < 0.75:
            return finish(
                "insufficient_containment_geometry"
            )

        # Compatibility is not relationship confirmation.

        return finish(
            "compatible_containment_candidate",
            compatible=True,
        )

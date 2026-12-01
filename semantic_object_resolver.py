from scene_vocabulary import normalize_text

from semantic_synset_reliability import (
    inspect_object_synsets,
)

from semantic_object_classifier import (
    classify_synset,
)

from semantic_capabilities import (
    synset_capabilities,
    dictionary_semantic_evidence,
)


class SemanticObjectResolver:

    def __init__(self, visual_domain=None):

        self.visual_domain = visual_domain

    def resolve(self, obj):

        if not isinstance(obj, dict):
            obj = {}

        inspection = inspect_object_synsets(obj)

        name = normalize_text(
            inspection["name"]
        )

        reliable = inspection["reliable_synsets"]
        suspicious = inspection["suspicious_synsets"]

        dictionary = dictionary_semantic_evidence(
            name
        )

        result = {
            "name": name,
            "status": "unknown",
            "source": "none",
            "categories": [],
            "capabilities": [],
            "possible_categories": list(
                dictionary["possible_categories"]
            ),
            "possible_capabilities": list(
                dictionary["possible_capabilities"]
            ),
            "reliable_synsets": list(reliable),
            "suspicious_synsets": list(suspicious),
            "annotation_details": inspection["details"],
            "dictionary_evidence": dictionary,
            "visual_domain_evidence": None,
            "prior_categories": [],
            "prior_capabilities": [],
        }

        # Level 1: Compatible annotated evidence

        if reliable:

            categories = []
            capabilities = []

            for synset in reliable:

                cat = classify_synset(synset)
                cap = synset_capabilities(synset)

                if cat is None or cap is None:
                    continue

                categories.append(set(cat))
                capabilities.append(set(cap))

            if categories:

                agreed_categories = set.intersection(
                    *categories
                )

                possible_categories = set.union(
                    *categories
                )

                agreed_capabilities = set.intersection(
                    *capabilities
                )

                possible_capabilities = set.union(
                    *capabilities
                )

                conflict = (
                    agreed_categories != possible_categories
                    or agreed_capabilities != possible_capabilities
                    or bool(suspicious)
                )

                if conflict:
                    status = "ambiguous"

                elif agreed_categories or agreed_capabilities:
                    status = "classified"

                else:
                    status = "unclassified"

                result.update({
                    "status": status,
                    "source": "compatible_annotations",
                    "categories": sorted(
                        agreed_categories
                    ),
                    "capabilities": sorted(
                        agreed_capabilities
                    ),
                    "possible_categories": sorted(
                        possible_categories
                    ),
                    "possible_capabilities": sorted(
                        possible_capabilities
                    ),
                })

                return result

        # Level 2: Full-name dictionary consensus

        if dictionary["status"] == "consensus":

            result.update({
                "status": "classified",
                "source": "dictionary_consensus",
                "categories": list(
                    dictionary["agreed_categories"]
                ),
                "capabilities": list(
                    dictionary["agreed_capabilities"]
                ),
            })

            return result

        # Level 3: Visual-domain prior
        # Keep probable evidence separate from
        # classified semantic evidence.

        if self.visual_domain is not None:

            recovered = self.visual_domain.recover(
                name
            )

            result["visual_domain_evidence"] = recovered

            if recovered["status"] == "recovered":

                synset = recovered["synset"]

                capabilities = synset_capabilities(
                    synset
                )

                result.update({
                    "status": "probable",
                    "source": "visual_domain_prior",
                    "prior_categories": list(
                        recovered["categories"]
                    ),
                    "prior_capabilities": sorted(
                        capabilities or []
                    ),
                })

                return result

        # Level 4: Preserve uncertainty

        result["status"] = dictionary["status"]

        return result

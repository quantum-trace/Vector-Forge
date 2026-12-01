from collections import Counter, defaultdict

from scene_vocabulary import normalize_text

from semantic_synset_reliability import (
    check_synset_reliability,
)

from semantic_object_classifier import (
    classify_synset,
)


RELIABLE_STATUSES = {
    "direct_lemma_match",
    "dictionary_sense_match",
}


class VisualDomainSemantics:

    def __init__(
        self,
        graphs,
        excluded_image_ids=None,
        min_support=3,
        min_share=0.95,
    ):

        self.min_support = min_support
        self.min_share = min_share

        self.excluded_image_ids = {
            int(image_id)
            for image_id in (
                excluded_image_ids or []
            )
        }

        self.sense_counts = defaultdict(Counter)
        self.support_images = defaultdict(set)

        self.training_image_ids = set()

        self.build(graphs)

    def build(self, graphs):

        seen = set()

        for image_id, graph in graphs.items():

            image_id = int(image_id)

            if image_id in self.excluded_image_ids:
                continue

            self.training_image_ids.add(image_id)

            for obj in graph["objects"]:

                names = obj.get("names") or []

                if not names:
                    continue

                name = normalize_text(names[0])

                synsets = obj.get("synsets") or []

                if len(set(synsets)) != 1:
                    continue

                synset = synsets[0]

                reliability = check_synset_reliability(
                    name,
                    synset,
                )

                if reliability not in RELIABLE_STATUSES:
                    continue

                key = (image_id, name, synset)

                if key in seen:
                    continue

                seen.add(key)

                self.sense_counts[name][synset] += 1

                self.support_images[name].add(image_id)

        self.total_records = len(seen)

    def recover(self, name):

        name = normalize_text(name)

        result = {
            "name": name,
            "status": "unknown",
            "synset": None,
            "categories": [],
            "support": 0,
            "total_support": 0,
            "share": 0.0,
            "source": "visual_domain_prior",
        }

        counts = self.sense_counts.get(name)

        if not counts:

            result["reason"] = "unknown_object_name"

            return result

        ranked = sorted(
            counts.items(),
            key=lambda item: (-item[1], item[0]),
        )

        synset, support = ranked[0]

        total_support = sum(counts.values())

        share = support / total_support

        result.update({
            "support": support,
            "total_support": total_support,
            "share": share,
        })

        if (
            len(ranked) > 1
            and ranked[1][1] == support
        ):

            result["reason"] = "tied_sense_support"

            return result

        if support < self.min_support:

            result["reason"] = "insufficient_support"

            return result

        if share < self.min_share:

            result["reason"] = "insufficient_agreement"

            return result

        categories = classify_synset(synset)

        if categories is None:

            result["reason"] = "invalid_semantic_sense"

            return result

        result.update({
            "status": "recovered",
            "synset": synset,
            "categories": sorted(categories),
            "reason": "supported_visual_domain_prior",
        })

        return result

    def statistics(self):

        return {
            "training_images": len(
                self.training_image_ids
            ),
            "excluded_images": len(
                self.excluded_image_ids
            ),
            "supported_names": len(
                self.sense_counts
            ),
            "total_records": self.total_records,
            "min_support": self.min_support,
            "min_share": self.min_share,
        }

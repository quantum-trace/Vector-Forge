"""Structured scene graph retrieval for VectorForge."""

import json
import re
from pathlib import Path
from functools import lru_cache


PROJECT = Path(__file__).resolve().parent

DEFAULT_GRAPH_PATH = (
    PROJECT
    / "datasets"
    / "visual_genome"
    / "pilot"
    / "annotations"
    / "scene_graphs_1000.jsonl"
)


def normalize_text(value):

    if not isinstance(value, str):
        return ""

    value = value.casefold().strip()

    value = re.sub(r"[_-]+", " ", value)
    value = re.sub(r"\s+", " ", value)

    return value


def normalize_values(values):

    return list(dict.fromkeys(
        normalized
        for value in (values or [])
        if (normalized := normalize_text(value))
    ))


class SceneGraphEngine:

    def __init__(self, graph_path=DEFAULT_GRAPH_PATH):

        self.graph_path = Path(graph_path)
        self.graphs = {}

        self.load()

    def load(self):

        if not self.graph_path.is_file():
            self.graphs = {}
            return

        graphs = {}

        with self.graph_path.open(
            encoding="utf-8"
        ) as source:

            for line in source:

                if not line.strip():
                    continue

                graph = json.loads(line)

                image_id = int(graph["image_id"])

                if image_id in graphs:
                    raise ValueError(
                        f"Duplicate graph ID: {image_id}"
                    )

                graphs[image_id] = graph

        self.graphs = graphs

    def __len__(self):

        return len(self.graphs)

    def get_graph(self, image_id):

        return self.graphs.get(int(image_id))

    def get_graph_by_key(self, image_key):

        if not isinstance(image_key, str):
            return None

        if not image_key.startswith("visual_genome/"):
            return None

        filename = Path(image_key).stem

        if not filename.isdigit():
            return None

        return self.get_graph(int(filename))

    def get_graph_by_vector_id(
        self, vector_id, mapping
    ):

        image_key = next(
            (
                key
                for key, value in mapping.items()
                if int(value) == int(vector_id)
            ),
            None,
        )

        return self.get_graph_by_key(image_key)

    def normalize_graph(self, graph):

        if graph is None:
            return None

        objects = {}

        for obj in graph["objects"]:

            object_id = int(obj["object_id"])

            names = normalize_values(
                obj.get("names")
            )

            objects[object_id] = {
                "object_id": object_id,
                "primary_name": (
                    names[0] if names else ""
                ),
                "secondary_names": names[1:],
                "synsets": list(
                    obj.get("synsets") or []
                ),
                "attributes": normalize_values(
                    obj.get("attributes")
                ),
                "bbox": {
                    "x": obj.get("x"),
                    "y": obj.get("y"),
                    "width": obj.get("w"),
                    "height": obj.get("h"),
                },
            }

        relationships = []

        for rel in graph["relationships"]:

            subject_id = int(rel["subject_id"])
            object_id = int(rel["object_id"])

            if (
                subject_id not in objects
                or object_id not in objects
            ):
                continue

            relationships.append({
                "relationship_id": rel.get(
                    "relationship_id"
                ),
                "subject_id": subject_id,
                "subject": objects[
                    subject_id
                ]["primary_name"],
                "predicate": normalize_text(
                    rel.get("predicate")
                ),
                "object_id": object_id,
                "object": objects[
                    object_id
                ]["primary_name"],
                "synsets": list(
                    rel.get("synsets") or []
                ),
            })

        return {
            "image_id": int(graph["image_id"]),
            "objects": list(objects.values()),
            "relationships": relationships,
        }

    def get_normalized_graph(self, image_key):

        graph = self.get_graph_by_key(image_key)

        return self.normalize_graph(graph)


@lru_cache(maxsize=1)
def get_scene_graph_engine():

    return SceneGraphEngine()

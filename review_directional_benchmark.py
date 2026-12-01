import json
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(
    "calibration_output/directional_benchmark"
)

SOURCE = ROOT / "benchmark_candidates.json"
OUTPUT = ROOT / "benchmark_validated.json"

st.set_page_config(
    page_title="VectorForge Benchmark Review",
    layout="wide",
)

st.title("VectorForge Relationship Benchmark")

if not OUTPUT.exists():

    data = json.loads(SOURCE.read_text())

    OUTPUT.write_text(
        json.dumps(data, indent=2)
    )


def load_data():

    return json.loads(OUTPUT.read_text())


def save_data(data):

    queries = [
        query
        for item in data["images"]
        for query in item["queries"]
    ]

    completed = all(
        query["ground_truth"] is not None
        for query in queries
    )

    data["validation_status"] = (
        "completed" if completed else "pending"
    )

    temporary = OUTPUT.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=2)
    )

    temporary.replace(OUTPUT)


data = load_data()
images = data["images"]

if "review_index" not in st.session_state:

    st.session_state.review_index = next(
        (
            i for i, item in enumerate(images)
            if any(
                q["ground_truth"] is None
                for q in item["queries"]
            )
        ),
        0,
    )

all_queries = [
    q
    for item in images
    for q in item["queries"]
]

reviewed = sum(
    q["ground_truth"] is not None
    for q in all_queries
)

st.progress(
    reviewed / len(all_queries),
    text=f"{reviewed}/{len(all_queries)} queries reviewed",
)

index = st.session_state.review_index
item = images[index]

st.subheader(
    f"Image {index + 1} of {len(images)}"
)

st.caption(
    f"Visual Genome ID: {item['image_id']}"
)

left, right = st.columns([1, 1])

with left:

    with Image.open(item["image_path"]) as image:

        st.image(
            image.copy(),
            use_container_width=True,
        )

with right:

    st.markdown("### Verify each relationship")

    st.caption(
        "Judge the visible image, not the original "
        "dataset annotation."
    )

    options = [
        "Not reviewed",
        "True",
        "False",
        "Uncertain",
    ]

    label_map = {
        "Not reviewed": None,
        "True": True,
        "False": False,
        "Uncertain": "uncertain",
    }

    selected_labels = []

    for i, query in enumerate(item["queries"]):

        current = query["ground_truth"]

        if current is True:
            default = 1

        elif current is False:
            default = 2

        elif current == "uncertain":
            default = 3

        else:
            default = 0

        label = st.radio(
            query["query"],
            options,
            index=default,
            horizontal=True,
            key=f"label_{index}_{i}",
        )

        selected_labels.append(
            label_map[label]
        )

    st.divider()

    previous, save, following = st.columns(3)

    with previous:

        if st.button(
            "Previous",
            disabled=index == 0,
        ):

            st.session_state.review_index -= 1
            st.rerun()

    with save:

        if st.button("Save labels"):

            for query, label in zip(
                item["queries"],
                selected_labels,
            ):

                query["ground_truth"] = label

            save_data(data)
            st.rerun()

    with following:

        if st.button(
            "Save & Next",
            type="primary",
        ):

            if any(
                label is None
                for label in selected_labels
            ):

                st.warning(
                    "Please review all three queries."
                )

            else:

                for query, label in zip(
                    item["queries"],
                    selected_labels,
                ):

                    query["ground_truth"] = label

                save_data(data)

                if index < len(images) - 1:

                    st.session_state.review_index += 1

                st.rerun()

st.divider()

if reviewed == len(all_queries):

    st.success("Benchmark review complete!")

st.caption(f"Labels saved to: {OUTPUT}")

"""Controlled vocabulary for standalone object actions."""

from scene_graph_engine import normalize_text


ACTION_ALIASES = {
    "barking": {
        "bark", "barks", "barking",
    },
    "running": {
        "run", "runs", "running",
    },
    "sleeping": {
        "sleep", "sleeps", "sleeping", "asleep",
    },
    "flying": {
        "fly", "flies", "flying",
    },
    "smiling": {
        "smile", "smiles", "smiling",
    },
    "standing": {
        "stand", "stands", "standing",
    },
    "sitting": {
        "sit", "sits", "sitting", "seated",
    },
    "walking": {
        "walk", "walks", "walking",
    },
    "jumping": {
        "jump", "jumps", "jumping",
    },
    "swimming": {
        "swim", "swims", "swimming",
    },
    "eating": {
        "eat", "eats", "eating",
    },
    "drinking": {
        "drink", "drinks", "drinking",
    },
    "playing": {
        "play", "plays", "playing",
    },
    "lying": {
        "lie", "lies", "lying",
        "laying",
    },
    "resting": {
        "rest", "rests", "resting",
    },
    "looking": {
        "look", "looks", "looking",
    },
    "crying": {
        "cry", "cries", "crying",
    },
    "laughing": {
        "laugh", "laughs", "laughing",
    },
}


ACTION_LOOKUP = {}

for canonical, aliases in ACTION_ALIASES.items():

    for alias in aliases | {canonical}:

        alias = normalize_text(alias)

        if (
            alias in ACTION_LOOKUP
            and ACTION_LOOKUP[alias] != canonical
        ):
            raise ValueError(
                f"Ambiguous action alias: {alias}"
            )

        ACTION_LOOKUP[alias] = canonical


def canonical_action(value):

    value = normalize_text(value)

    return ACTION_LOOKUP.get(value)


def is_supported_action(value):

    return canonical_action(value) is not None


def action_matches(requested, observed):

    requested = canonical_action(requested)
    observed = canonical_action(observed)

    return bool(
        requested
        and observed
        and requested == observed
    )

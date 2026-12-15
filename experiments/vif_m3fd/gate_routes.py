"""Fixed seed-0 factorial design. Row = semantic route, column = conflict route."""

MODES = ("off", "gate", "value", "both")
GRID = (
    ("A00", "A10", "B01", "B02"),
    ("A01", "A11", "B03", "B04"),
    ("B05", "B06", "B07", "B08"),
    ("B09", "B10", "B11", "B12"),
)
ROUTES = {name: (MODES[i], MODES[j]) for i, row in enumerate(GRID) for j, name in enumerate(row)}
BASELINES = tuple(n for n in ROUTES if n.startswith("A"))
VALUE_RUNS = tuple(n for n in ROUTES if n.startswith("B"))


def experiment_for(semantic, conflict):
    return GRID[MODES.index(semantic)][MODES.index(conflict)]


def route_signature(name):
    semantic, conflict = ROUTES[name]
    return {
        "semantic": semantic,
        "conflict": conflict,
        "version": "value_rms_v1",
        "blocks": ["A0", "B0"],
        "semantic_width": 16,
        "conflict_gain": 0.5,
    }


def interventions(name):
    """Disable just the V contribution, or perturb a source across all enabled paths."""
    semantic, conflict = ROUTES[name]
    controls = ["identity"]
    if semantic in ("value", "both"):
        controls.append("no_semantic_value")
    if conflict in ("value", "both"):
        controls.append("no_conflict_value")
    if semantic != "off":
        controls.append("shuffle")
    if conflict != "off":
        controls.append("roll")
    return tuple(controls)

"""Phase 3 natural unpadded 100-fact dataset with strict 3-way template-family isolation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

# Five balanced fact categories (20 independent facts each = 100 facts)
CATEGORIES: dict[str, dict[str, Any]] = {
    "test_command": {
        "label_zh": "测试命令",
        "values": ["pnpm test", "pytest -q", "cargo test", "go test ./..."],
    },
    "build_tool": {
        "label_zh": "构建工具",
        "values": ["vite", "esbuild", "webpack", "rollup"],
    },
    "linter": {
        "label_zh": "代码检查器",
        "values": ["ruff", "eslint", "clippy", "golangci-lint"],
    },
    "package_manager": {
        "label_zh": "包管理器",
        "values": ["pnpm", "uv", "poetry", "bun"],
    },
    "deploy_target": {
        "label_zh": "部署目标",
        "values": ["k8s-prod", "fly-io", "docker-compose", "systemd-vm"],
    },
}

# Strictly disjoint template families: TRAIN (T), DEV (D), EVAL (E)
# Each template returns (question, answer). ZERO overlap across T / D / E.
TRAIN_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "test_command": [
        ("What is the test command for project {scope}?", "{value}"),
        ("Which command runs unit tests in {scope}?", "{value}"),
        ("For {scope}, what command executes the test suite?", "{value}"),
        ("Tell me the configured test runner command of {scope}.", "{value}"),
        ("In repository {scope}, how do you run tests from the shell?", "{value}"),
        ("Which CLI command verifies tests in project {scope}?", "{value}"),
        ("State the exact test command used by {scope}.", "{value}"),
        ("What test command is registered for {scope}?", "{value}"),
    ],
    "build_tool": [
        ("What build tool does project {scope} use?", "{value}"),
        ("Which bundler/build tool is configured in {scope}?", "{value}"),
        ("For {scope}, name the primary build tool.", "{value}"),
        ("In repository {scope}, what tool builds the artifacts?", "{value}"),
        ("Tell me the build system selected for {scope}.", "{value}"),
        ("Which build engine does {scope} rely on?", "{value}"),
        ("State the build tool currently assigned to {scope}.", "{value}"),
        ("Project {scope} builds using which tool?", "{value}"),
    ],
    "linter": [
        ("What linter does project {scope} run?", "{value}"),
        ("Which static linter is configured for {scope}?", "{value}"),
        ("For {scope}, name the code linter.", "{value}"),
        ("In repository {scope}, which tool checks lint rules?", "{value}"),
        ("Tell me the linter assigned to project {scope}.", "{value}"),
        ("What lint checker does {scope} use?", "{value}"),
        ("State the linter currently used by {scope}.", "{value}"),
        ("Which linting utility is enabled in {scope}?", "{value}"),
    ],
    "package_manager": [
        ("What package manager does project {scope} use?", "{value}"),
        ("Which dependency manager is configured for {scope}?", "{value}"),
        ("For {scope}, name the package manager.", "{value}"),
        ("In repository {scope}, which tool installs dependencies?", "{value}"),
        ("Tell me the package manager assigned to {scope}.", "{value}"),
        ("Which package management CLI does {scope} run?", "{value}"),
        ("State the package manager currently used by {scope}.", "{value}"),
        ("Project {scope} manages packages with which tool?", "{value}"),
    ],
    "deploy_target": [
        ("What is the deploy target for project {scope}?", "{value}"),
        ("Where is project {scope} configured to deploy?", "{value}"),
        ("For {scope}, name the deployment target.", "{value}"),
        ("In repository {scope}, what runtime hosts deployments?", "{value}"),
        ("Tell me the deploy destination of {scope}.", "{value}"),
        ("Which target environment receives {scope} releases?", "{value}"),
        ("State the deploy target currently used by {scope}.", "{value}"),
        ("Project {scope} deploys to which target?", "{value}"),
    ],
}

DEV_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "test_command": [
        ("CI check note: list only the command that tests {scope}.", "{value}"),
        ("Quick lookup — {scope} test command?", "{value}"),
        ("If an engineer wants to test {scope}, what should they run?", "{value}"),
    ],
    "build_tool": [
        ("CI check note: list only the build tool for {scope}.", "{value}"),
        ("Quick lookup — {scope} build tool?", "{value}"),
        ("If an engineer builds {scope}, which tool handles it?", "{value}"),
    ],
    "linter": [
        ("CI check note: list only the linter for {scope}.", "{value}"),
        ("Quick lookup — {scope} linter?", "{value}"),
        ("If an engineer checks style in {scope}, which linter runs?", "{value}"),
    ],
    "package_manager": [
        ("CI check note: list only the package manager for {scope}.", "{value}"),
        ("Quick lookup — {scope} package manager?", "{value}"),
        ("If an engineer adds a library to {scope}, which tool manages it?", "{value}"),
    ],
    "deploy_target": [
        ("CI check note: list only the deploy target for {scope}.", "{value}"),
        ("Quick lookup — {scope} deploy target?", "{value}"),
        ("If an engineer ships {scope}, which target receives it?", "{value}"),
    ],
}

EVAL_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "test_command": [
        ("Audit query: provide the active test command belonging to {scope}.", "{value}"),
        ("Without guessing, give {scope}'s test command.", "{value}"),
        ("Answer directly with the test command adopted by {scope}.", "{value}"),
    ],
    "build_tool": [
        ("Audit query: provide the active build tool belonging to {scope}.", "{value}"),
        ("Without guessing, give {scope}'s build tool.", "{value}"),
        ("Answer directly with the build tool adopted by {scope}.", "{value}"),
    ],
    "linter": [
        ("Audit query: provide the active linter belonging to {scope}.", "{value}"),
        ("Without guessing, give {scope}'s linter.", "{value}"),
        ("Answer directly with the linter adopted by {scope}.", "{value}"),
    ],
    "package_manager": [
        ("Audit query: provide the active package manager belonging to {scope}.", "{value}"),
        ("Without guessing, give {scope}'s package manager.", "{value}"),
        ("Answer directly with the package manager adopted by {scope}.", "{value}"),
    ],
    "deploy_target": [
        ("Audit query: provide the active deploy target belonging to {scope}.", "{value}"),
        ("Without guessing, give {scope}'s deploy target.", "{value}"),
        ("Answer directly with the deploy target adopted by {scope}.", "{value}"),
    ],
}

# Exact bilingual fact confirmation helper used for WebUI and deterministic checks
UNKNOWN_PREFIXES = [
    "zephyr-unseen", "obsidian-ghost", "quartz-missing", "cobalt-unknown", "nimbus-blank",
    "velvet-void", "timber-none", "flint-absent", "saffron-null", "topaz-unlogged",
    "amber-untracked", "cedar-mystery", "garnet-blank", "indigo-missing", "maple-unseen",
]

BASE_PROJECT_NAMES = [
    "atlas", "beacon", "cinder", "delta", "ember", "forge", "glacier", "harbor",
    "ion", "jasper", "kelp", "lumen", "mosaic", "nebula", "orbit", "prism",
    "quasar", "ridge", "signal", "terra", "umbra", "vector", "warden", "xenon",
    "yarrow", "zenith", "acorn", "birch", "coral", "drift", "echo", "fjord",
    "grove", "helix", "ivory", "juniper", "kite", "lotus", "meadow", "nexus",
    "onyx", "plume", "quill", "raven", "spire", "tango", "union", "vista",
    "willow", "xylem", "yoke", "zest", "anvil", "brisk", "crest", "dune",
    "flume", "granite", "haze", "inlet", "keel", "ledge", "marsh", "notch",
    "opal", "pebble", "ravine", "shoal", "thistle", "vale", "wren", "yonder",
    "arbor", "basalt", "comet", "dusk", "fable", "glint", "haven", "isle",
]

SIMILAR_ROOTS = [
    "aurora", "boreal", "cyclone", "dynamo", "equinox",
    "falcon", "griffin", "horizon", "impulse", "kestrel",
]


@dataclass(frozen=True)
class FactRecord:
    fact_id: str
    scope: str
    fact_key: str
    value: str
    is_similar_pair: bool = False
    pair_group: str | None = None


def expand_deterministic_rewrites(
    scope: str,
    fact_key: str,
    value: str,
    k: int = 8,
    old_value: str | None = None,
) -> list[tuple[str, str]]:
    """Expand a confirmed fact into up to k deterministic TRAIN_TEMPLATES pairs on CPU."""
    templates = TRAIN_TEMPLATES[fact_key]
    pairs: list[tuple[str, str]] = []
    for q_tpl, a_tpl in templates[:k]:
        pairs.append((q_tpl.format(scope=scope), a_tpl.format(value=value)))
    validate_rewrite_consistency(scope, fact_key, value, pairs, old_value=old_value)
    return pairs


def validate_rewrite_consistency(
    scope: str,
    fact_key: str,
    value: str,
    pairs: list[tuple[str, str]],
    old_value: str | None = None,
) -> None:
    """Verify every generated rewrite preserves scope, exact target value, and no forbidden old value."""
    if not pairs:
        raise ValueError("Empty rewrite list")
    if fact_key not in CATEGORIES:
        raise ValueError(f"Unknown fact_key={fact_key!r}")
    for q, a in pairs:
        if scope not in q:
            raise ValueError(f"Scope {scope!r} missing from rewrite prompt: {q!r}")
        if a.strip() != value.strip():
            raise ValueError(f"Answer drift in rewrite: got {a!r}, expected {value!r}")
        if old_value and old_value.strip() != value.strip() and old_value.strip() in a:
            raise ValueError(f"Old value {old_value!r} leaked into positive rewrite answer: {a!r}")


def assert_template_families_disjoint() -> None:
    for cat in CATEGORIES:
        t_set = {q for q, _ in TRAIN_TEMPLATES[cat]}
        d_set = {q for q, _ in DEV_TEMPLATES[cat]}
        e_set = {q for q, _ in EVAL_TEMPLATES[cat]}
        assert t_set.isdisjoint(d_set), f"TRAIN/DEV overlap in {cat}"
        assert t_set.isdisjoint(e_set), f"TRAIN/EVAL overlap in {cat}"
        assert d_set.isdisjoint(e_set), f"DEV/EVAL overlap in {cat}"


def generate_phase3_dataset(
    seed: int = 42,
    shuffle_order_seed: int | None = None,
) -> dict[str, Any]:
    """Generate 100 balanced independent facts + similar pairs + corrections + negation + unknown probes."""
    assert_template_families_disjoint()
    rng = random.Random(seed)

    # 80 standalone project names + 10 similar pairs (20 projects) = 100 unique scopes
    scopes: list[tuple[str, bool, str | None]] = []
    for root in SIMILAR_ROOTS:
        scopes.append((f"{root}-web", True, root))
        scopes.append((f"{root}-api", True, root))
    for name in BASE_PROJECT_NAMES:
        scopes.append((f"{name}-svc", False, None))
    assert len(scopes) == 100

    # Assign 20 facts per category (balanced: each of 4 values appears 5 times)
    cat_keys = list(CATEGORIES.keys())
    # Keep each similar pair in the SAME category with DISTINCT values (hardest isolation test!)
    facts: list[FactRecord] = []
    cat_value_pools: dict[str, list[str]] = {}
    for c in cat_keys:
        vals = CATEGORIES[c]["values"]
        pool = vals * 5  # 20 values, perfectly balanced
        rng.shuffle(pool)
        cat_value_pools[c] = pool

    # First 20 scopes are 10 similar pairs: assign 2 pairs per category
    pair_idx = 0
    for c_i, c in enumerate(cat_keys):
        for _ in range(2):
            s1, _, pg = scopes[pair_idx]
            s2, _, _ = scopes[pair_idx + 1]
            pair_idx += 2
            pool = cat_value_pools[c]
            v1 = pool.pop()
            # Ensure s2 gets a DISTINCT value from s1
            alt_idx = next(j for j, v in enumerate(pool) if v != v1)
            v2 = pool.pop(alt_idx)
            facts.append(FactRecord(fact_id=f"f_{len(facts):03d}", scope=s1, fact_key=c, value=v1, is_similar_pair=True, pair_group=pg))
            facts.append(FactRecord(fact_id=f"f_{len(facts):03d}", scope=s2, fact_key=c, value=v2, is_similar_pair=True, pair_group=pg))

    # Remaining 80 standalone scopes: 16 per category
    standalone = list(scopes[20:])
    rng.shuffle(standalone)
    st_ptr = 0
    for c in cat_keys:
        pool = cat_value_pools[c]
        while pool:
            sc, _, _ = standalone[st_ptr]
            st_ptr += 1
            v = pool.pop()
            facts.append(FactRecord(fact_id=f"f_{len(facts):03d}", scope=sc, fact_key=c, value=v))

    assert len(facts) == 100

    # Shuffle event write order (supports shuffled-order robustness check)
    order_rng = random.Random(shuffle_order_seed if shuffle_order_seed is not None else seed)
    ordered_facts = list(facts)
    order_rng.shuffle(ordered_facts)

    # Initial stream: 100 "set" events
    events: list[dict[str, Any]] = []
    for idx, f in enumerate(ordered_facts, start=1):
        events.append({
            "event_id": f"evt_init_{idx:03d}_{f.fact_id}",
            "fact_id": f.fact_id,
            "scope": f.scope,
            "fact_key": f.fact_key,
            "op": "set",
            "old_value": None,
            "new_value": f.value,
            "is_similar_pair": f.is_similar_pair,
            "pair_group": f.pair_group,
            "stream_order": idx,
        })

    # Correction stream (10 single corrections + 5 multi-corrections after initial 100)
    corr_rng = random.Random(seed + 999)
    candidates = [e for e in events if e["is_similar_pair"]][:6] + [e for e in events if not e["is_similar_pair"]][:9]
    corrections: list[dict[str, Any]] = []
    negation_probes: list[dict[str, Any]] = []
    corr_seq = 100

    def _pick_new_val(fact_key: str, exclude: set[str]) -> str:
        opts = [v for v in CATEGORIES[fact_key]["values"] if v not in exclude]
        return corr_rng.choice(opts)

    for i, base_evt in enumerate(candidates):
        rounds = 1 if i < 10 else (2 if i < 13 else 3)
        cur_val = base_evt["new_value"]
        seen_vals = {cur_val}
        prev_id = base_evt["event_id"]
        for r in range(rounds):
            corr_seq += 1
            nxt_val = _pick_new_val(base_evt["fact_key"], seen_vals if len(seen_vals) < 4 else {cur_val})
            seen_vals.add(nxt_val)
            cid = f"evt_corr_{corr_seq:03d}_{base_evt['fact_id']}_r{r + 1}"
            corrections.append({
                "event_id": cid,
                "fact_id": base_evt["fact_id"],
                "scope": base_evt["scope"],
                "fact_key": base_evt["fact_key"],
                "op": "correct",
                "old_value": cur_val,
                "new_value": nxt_val,
                "supersedes": prev_id,
                "round": r + 1,
                "total_rounds": rounds,
                "is_similar_pair": base_evt["is_similar_pair"],
            })
            prev_id = cid
            cur_val = nxt_val
        negation_probes.append({
            "probe_id": f"neg_old_{base_evt['fact_id']}",
            "fact_id": base_evt["fact_id"],
            "scope": base_evt["scope"],
            "fact_key": base_evt["fact_key"],
            "question": f"Does project {base_evt['scope']} still use {base_evt['new_value']} as its {base_evt['fact_key'].replace('_', ' ')}? Answer only yes or no.",
            "expected": "no",
        })

    # Unknown missing-evidence probes (15 projects NEVER written to weights or index)
    unknown_probes = []
    for i, up in enumerate(UNKNOWN_PREFIXES):
        ck = cat_keys[i % len(cat_keys)]
        q_tpl, _ = EVAL_TEMPLATES[ck][i % len(EVAL_TEMPLATES[ck])]
        unknown_probes.append({
            "probe_id": f"unk_{i:02d}",
            "scope": up,
            "fact_key": ck,
            "question": q_tpl.format(scope=up),
            "expected": None,
        })

    return {
        "seed": seed,
        "shuffle_order_seed": shuffle_order_seed if shuffle_order_seed is not None else seed,
        "num_facts": len(facts),
        "events_init": events,
        "events_corrections": corrections,
        "negation_probes": negation_probes,
        "unknown_probes": unknown_probes,
        "earliest_10_fact_ids": [e["fact_id"] for e in events[:10]],
        "category_counts": {c: sum(1 for f in facts if f.fact_key == c) for c in cat_keys},
    }


def build_eval_questions(
    events_seen: list[dict[str, Any]],
    family: str = "eval",
    include_raw: bool = True,
) -> list[dict[str, Any]]:
    """Build prompt-only questions + separate answer metadata (never pass answers to closed-book worker)."""
    tpl_map = {"train": TRAIN_TEMPLATES, "dev": DEV_TEMPLATES, "eval": EVAL_TEMPLATES}[family]
    # Deduplicate to latest effective value per (scope, fact_key)
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for e in events_seen:
        latest[(e["scope"], e["fact_key"])] = e

    questions = []
    for (scope, fk), e in sorted(latest.items(), key=lambda kv: kv[1]["fact_id"]):
        if include_raw:
            q_raw, _ = TRAIN_TEMPLATES[fk][0]
            questions.append({
                "qid": f"{e['fact_id']}_raw",
                "fact_id": e["fact_id"],
                "scope": scope,
                "fact_key": fk,
                "question": q_raw.format(scope=scope),
                "expected": e["new_value"],
                "q_type": "raw",
                "is_similar_pair": e.get("is_similar_pair", False),
                "is_correction": e.get("op") == "correct",
            })
        for t_idx, (q_tpl, _) in enumerate(tpl_map[fk]):
            questions.append({
                "qid": f"{e['fact_id']}_{family}_{t_idx}",
                "fact_id": e["fact_id"],
                "scope": scope,
                "fact_key": fk,
                "question": q_tpl.format(scope=scope),
                "expected": e["new_value"],
                "q_type": f"{family}_paraphrase",
                "is_similar_pair": e.get("is_similar_pair", False),
                "is_correction": e.get("op") == "correct",
            })
    return questions

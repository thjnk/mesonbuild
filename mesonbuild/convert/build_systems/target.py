#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Meson Development Team

from __future__ import annotations
import itertools
import typing as T
from dataclasses import dataclass
from enum import Enum, IntEnum, IntFlag
from collections import defaultdict

from mesonbuild.hermetic.hermetic_platform import HermeticPlatformInstance
from mesonbuild.convert.common_defs import (
    DEFAULT_VAL,
    CustomSelect,
    FlagScope,
    SelectId,
    SelectInstance,
    SelectKind,
)
from mesonbuild.convert.instance.convert_instance_custom_target import ConvertInstanceCustomTarget
from mesonbuild.convert.instance.convert_instance_build_target import RustABI


class ConvertAttr(Enum):
    # Common attributes (1-100)
    INCLUDES = 1
    LDFLAGS = 2  # LinkOpts in Bazel
    NAME = 3
    OUT = 4
    PYTHON_MAIN = 5
    RUSTFLAGS = 6
    RUST_CRATE_NAME = 7
    RUST_CRATE_ROOT = 8
    RUST_EDITION = 9
    RUST_PROC_MACROS = 10
    SRCS = 11
    TOOLS = 12

    # Soong-specific attributes (101-200)
    SOONG_APEX_AVAILABLE = 101
    SOONG_BINDGEN_FLAGS = 102
    SOONG_CFLAGS = 103
    SOONG_CPPFLAGS = 104
    SOONG_CPP_STD = 105
    SOONG_C_STD = 106
    SOONG_DEFAULTS = 107
    SOONG_ENABLED = 108
    SOONG_EXPORT_GENERATED_HEADERS = 109
    SOONG_EXTRA_INCLUDE_DIR_DEPS = 110
    SOONG_GENERATED_HEADERS = 111
    SOONG_HANDLE_STATIC_INLINE = 112
    SOONG_HEADER_LIBS = 113
    SOONG_HOST_SUPPORTED = 114
    SOONG_LINKER_VERSION_SCRIPT = 115
    SOONG_PYTHON_LIBS = 116
    SOONG_RLIBS = 117
    SOONG_RUST_CFGS = 118
    SOONG_RUST_LIBS = 119
    SOONG_SHARED_LIBRARIES = 120
    SOONG_SOURCE_STEM = 121
    SOONG_STATIC_INLINE_LIBRARY = 122
    SOONG_STATIC_LIBRARIES = 123
    SOONG_STRICT_DEPS = 124
    SOONG_VENDOR = 125
    SOONG_VENDOR_AVAILABLE = 126
    SOONG_WHOLE_STATIC_LIBRARIES = 127
    SOONG_WRAPPER_SRC = 128

    # Bazel-specific attributes (201-300)
    BAZEL_DEPS = 201
    BAZEL_FLAGS = 202
    BAZEL_HDRS = 203


# Frozen set of Platform+CustomArgs (arch/os/custom1/custom2/...)
# which is used to form optimal select() branches
# e.g. {arm64, android, perfetto=default, platforms=none}
SelectPoint = T.FrozenSet[SelectInstance]


@dataclass(frozen=True)
class ConfigPoint:
    config: str
    point: SelectPoint


Axes = T.Tuple[SelectId, ...]  # e.g. (ARCH, OS, platforms)
Branch = T.Tuple[str, ...]  # e.g. ('arm64', 'android', 'none')
PointsByConfig = T.Dict[str, T.Set[SelectPoint]]

# Types of arms selection
class SelectMode(IntEnum):
    INCLUDE = 0  # value is present on specified arms
    # ("true"): ["perfetto.c"], (default): []

    EXCLUDE = 1  # value is globally present, except for specified arms
    # ("android", "none"): [], (default, default): ["platform_android.c"]

    SCOPED_EXCLUDE = 2  # value is present by default on a specific OS/Arch scope
    # (except for excluded custom variable arms)
    # ("android", "none"): [], ("android", default): ["android_only.c"], (default, default): []


# Sets of branches (paired with axes) where a Target's attribute value is present and absent
# Used to generate the minimal list of select() branches
@dataclass(frozen=True)
class TruthTable:
    axes: Axes
    present: T.FrozenSet[Branch]
    absent: T.FrozenSet[Branch]

    @property
    def is_universal(self) -> bool:
        return not self.absent

    # Drop axes which are not in 'idxs'
    def project(self, idxs: T.Tuple[int, ...]) -> T.Tuple[T.Set[Branch], T.Set[Branch]]:
        return (
            {tuple(pt[i] for i in idxs) for pt in self.present},
            {tuple(pt[i] for i in idxs) for pt in self.absent},
        )


# Ordered score (lower is better) used by _find_best_select() to pick
# the simplest SelectChoice for an attribute value.
#
# Fields are compared in priority order:
#  num_arms (len(include_arms) + len(exclude_arms)): Fewer explicit select() arms wins.
#  mode (SelectMode): prefers INCLUDE (0) < EXCLUDE (1) < SCOPED_EXCLUDE (2).
#  num_axes (len(sub_axes)): Prefers fewer axes in the select(...) key -
#    e.g. (os()) over (arch(), os())
#  axis_order (mapped via _AXIS_ORDER: OS=0, ARCH=1, CUSTOM=2): if two axis subsets tie
#    on arms, mode, and axis count, prefers OS over ARCH over CUSTOM.
@dataclass(frozen=True, order=True)
class SelectCost:
    num_arms: int
    mode: SelectMode
    num_axes: int
    axis_order: T.Tuple[int, ...]


# select() specification returned by _find_best_select() for a single attribute value
#
# perfetto.c:
# SelectChoice(axes=(perfetto,), mode=INCLUDE, include_arms=(('true',),), exclude_arms=())
#
# platform_android.c:
# SelectChoice(axes=(OS, platforms), mode=EXCLUDE,
#              include_arms=(), exclude_arms=(('android', 'none'),))
#
# android_only.c:
# SelectChoice(axes=(OS, platforms), mode=SCOPED_EXCLUDE,
#              include_arms=(('android', 'default'),), exclude_arms=(('android', 'none'),))
@dataclass(frozen=True)
class SelectChoice:
    axes: Axes
    mode: SelectMode
    include_arms: T.Tuple[Branch, ...]
    exclude_arms: T.Tuple[Branch, ...]


# Snapshot of everything evaluated across the entire 'convert' run, passed into
# consolidate_conditionals() for every target. Target only knows where its values
# were present - not the full set of configs.
@dataclass(frozen=True)
class ConsolidationUniverse:
    # every SelectPoint (arch, os, custom_vars...) evaluated and grouped by TOML [[config]] name
    seen_by_config: PointsByConfig
    # all [[custom_variable]] definitions from TOML
    custom_selects: T.Dict[SelectId, CustomSelect]


@dataclass
class SelectNode:
    select_ids: T.List[SelectId]
    select_tuples: T.List[T.Tuple[T.List[str], T.List[str]]]


_AXIS_ORDER = {SelectKind.OS: 0, SelectKind.ARCH: 1}


def _find_relevant_custom_axes(
    by_cfg: PointsByConfig,
    seen_by_cfg: PointsByConfig,
    custom_ids: T.Sequence[SelectId],
) -> Axes:
    """
    Finds custom axes (in custom_ids) that actually flip the value
    Parameters:
    - by_cfg: Map of config_name to SelectPoints where the value was present
    - seen_by_cfg: Map of config_name to ALL SelectPoints evaluated in that config
    - custom_ids: The set of all custom variable axes declared in the TOML
    """
    relevant: T.Set[SelectId] = set()
    for cfg, present in by_cfg.items():
        seen = seen_by_cfg.get(cfg, set()) | present
        for c_id in custom_ids:
            if c_id in relevant:
                continue
            groups: T.Dict[SelectPoint, T.Set[bool]] = defaultdict(set)
            for pt in seen:
                groups[frozenset(i for i in pt if i.select_id != c_id)].add(pt in present)
            if any(len(vals) > 1 for vals in groups.values()):
                relevant.add(c_id)
    return tuple(sorted(relevant))


def _build_truth_table(
    all_seen: T.Set[SelectPoint],
    all_present: T.Set[SelectPoint],
    axes: Axes,
    n_base: int,
    custom_selects: T.Dict[SelectId, CustomSelect],
    unvaried_platforms: T.Dict[SelectId, T.FrozenSet[Branch]],
) -> TruthTable:
    """
    Splits raw SelectPoints for one attribute value into a TruthTable:
    * present - points where the value is present
    * absent - points where the value is absent

    Parameters
    - all_seen: All SelectPoints evaluated across the whole run.
    - all_present: All SelectPoints where this attribute value appeared.
    - axes: Only the axes that matter for this value (irrelevant axes are already dropped).
    - n_base: Number of leading platform axes (2 for (ARCH, OS), 0 for Soong filegroup).
              pt[:n_base] is the platform (arch, os), and axes[n_base:] are the relevant
              custom axes.
    - custom_selects: CustomSelects from the TOML (used for possible_values).
    - unvaried_platforms: Precomputed platforms per custom axis that only ever saw DEFAULT_VAL.
    """
    def proj(pt: SelectPoint) -> Branch:
        m = {i.select_id: i.value for i in pt}
        return tuple(m.get(ax, DEFAULT_VAL) for ax in axes)

    truth: T.Dict[Branch, bool] = {proj(pt): False for pt in all_seen}
    for pt in all_present:
        truth[proj(pt)] = True

    # The loop is to expand platforms that never varied a custom variable
    # Example:
    # Source file 'platform_android.c' (from '138 hermetic basic'):
    # * android_cfg: ran with `platforms: {"default", "none"}`:
    #   file is present on "default", absent on "none".
    # * linux_cfg: only ever ran with platforms = "default": file is [always] present.
    #
    # Without the loop:
    # present = { ("arm64", "android", "default"),
    #             ("x86_64", "android", "default"),
    #             ("x86_64", "linux_glibc", "default") }
    # absent  = { ("arm64", "android", "none"),
    #             ("x86_64", "android", "none") }
    #
    # With the expansion loop:
    # Because Linux only ever saw platforms == {"default"}, the loop copies Linux's result
    # across all values of platforms:
    # present = { ("arm64", "android", "default"),
    #             ("x86_64", "android", "default"),
    #             ("x86_64", "linux_glibc", "default"),
    #             ("x86_64", "linux_glibc", "none") }
    # absent  = { ("arm64", "android", "none"),
    #             ("x86_64", "android", "none") }
    if n_base > 0:
        for idx, ax in enumerate(axes[n_base:], start=n_base):
            unvaried = unvaried_platforms[ax]
            for branch, is_present in list(truth.items()):
                if branch[:n_base] in unvaried:
                    for cval in custom_selects[ax].possible_values:
                        truth[branch[:idx] + (cval,) + branch[idx + 1:]] = is_present

    present = frozenset(k for k, v in truth.items() if v)
    absent = frozenset(k for k, v in truth.items() if not v)
    return TruthTable(axes, present, absent)


def _matches(pattern: Branch, branch: Branch) -> bool:
    return all(p == DEFAULT_VAL or p == b for p, b in zip(pattern, branch))


def _collapse_wildcards(
    primary: T.Set[Branch], opposite: T.Set[Branch]
) -> T.Tuple[T.Tuple[Branch, ...], T.Tuple[Branch, ...]]:
    """
    Soong select()'s "default" acts like a wildcard (*) matching any value unless a more
    specific arm overrides it.
    To comply with this logic the function performs the following:
    - drop redundant arms. When primary has both ("linux_glibc", default) and
      ("linux_glibc", "none"), remove ("linux_glibc", "none") - it will be covered by wildcard.
    - if a kept wildcard ("android", default) accidentally matches an opposite branch
      ("android", "none") then add ("android", "none") to blockers so Soong matches the blocker
      first.

    For branches with SCOPED_EXCLUDE:
        primary = present branches
        opposite = absent branches
    For branches with EXCLUDE:
        primary = absent branches
        opposite = present branches

    Examples:
    1. android_only.c, SCOPED_EXCLUDE on (OS, platforms)
        primary = {('android', 'default')}
        opposite = {('android', 'none'), ('linux_glibc', 'default'), ('linux_glibc', 'none')}
        Return:
        kept = (('android', 'default'),)
        blockers = (('android', 'none'),)
        Emits:
        (os, platforms) {
            ("android", "none"): [],
            ("android", default): ["android_only.c"],
            (default, default): []
        }

    2. platform_android.c, EXCLUDE on (OS, platforms)
        primary = {('android', 'none')}
        opposite = {('android', 'default'), ('linux_glibc', 'default'), ('linux_glibc', 'none')}
        Return:
        kept = (('android', 'none'),)
        blockers = ()
        Emits:
        (os, platforms) {
            ("android", "none"): [],
            (default, default): ["platform_android.c"]
        }
    """
    kept = set(primary)
    wildcards = [b for b in kept if DEFAULT_VAL in b]
    for b in list(kept):
        if b not in wildcards and any(_matches(w, b) for w in wildcards):
            kept.remove(b)

    blockers = {o for o in opposite if any(_matches(w, o) for w in kept)}
    if any(DEFAULT_VAL in e for e in blockers):
        for p in primary:
            if any(_matches(e, p) for e in blockers):
                kept.add(p)

    return tuple(sorted(kept)), tuple(sorted(blockers))


def _find_best_select(table: TruthTable) -> SelectChoice:
    """
    Find the simplest select() for a given TruthTable.
    Try every subset of axes (e.g. (OS), (OS, platforms), (ARCH, OS, platforms)). Skip any
    subset where present and absent overlap (not enough axes to tell them apart).
    Try the 3 modes that are legal for that subset:
    - INCLUDE: no default wildcards in present
    - EXCLUDE: every absent branch has a non-default custom var (so putting it on (default)
      won't leak onto unseen OS/Arch)
    - SCOPED_EXCLUDE: present uses a default wildcard within a specific OS/Arch scope (keeps
      (default, ...) empty)
    Pick the lowest SelectCost (fewest arms)

    Example 'platform_android.c' on (ARCH, OS, platforms):
    table.present = {
        ('arm64', 'android', 'default'),
        ('x86_64', 'android', 'default'),
        ('x86_64', 'linux_glibc', 'default'),
        ('x86_64', 'linux_glibc', 'none')}
    table.absent  = {
        ('arm64', 'android', 'none'),
        ('x86_64', 'android', 'none')}

    Projecting onto just (OS) (dropping ARCH and platforms) gives:
        t_proj = {('android',), ('linux_glibc',)}
        f_proj = {('android',)}
    ('android',) appears in both sets meaning os() alone can't tell whether
    platform_android.c is present or absent

    Projecting onto (OS, platforms)
        t_proj = {('android', 'default'), ('linux_glibc', 'default'), ('linux_glibc', 'none')}
        f_proj = {('android', 'none')}
    with SCOPED_EXCLUDE:
        inc_arms = (('android', 'default'), ('linux_glibc', 'default'))
        exc_arms = (('android', 'none'),)
        Requires 3 arms
    with EXCLUDE:
        exc_arms = (('android', 'none'),)
        inc_arms = ()
        Requires 1 arm - WINNER

    Projecting onto (ARCH, OS, platforms) needs 2+ arms
    """
    best_choice: T.Optional[SelectChoice] = None
    best_cost: T.Optional[SelectCost] = None
    n = len(table.axes)
    for r in range(1, n + 1):
        for idxs in itertools.combinations(range(n), r):
            t_proj, f_proj = table.project(idxs)
            if not t_proj.isdisjoint(f_proj):
                continue

            sub_axes = tuple(table.axes[i] for i in idxs)
            custom_idxs = tuple(
                i for i, a in enumerate(sub_axes) if a.select_kind is SelectKind.CUSTOM
            )
            axis_order = tuple(_AXIS_ORDER.get(a.select_kind, 2) for a in sub_axes)
            candidates: T.List[SelectChoice] = []

            if all(DEFAULT_VAL not in b for b in t_proj):
                candidates.append(
                    SelectChoice(sub_axes, SelectMode.INCLUDE, tuple(sorted(t_proj)), ())
                )

            if custom_idxs and all(any(b[i] != DEFAULT_VAL for i in custom_idxs) for b in f_proj):
                exc_arms, inc_arms = _collapse_wildcards(f_proj, t_proj)
                candidates.append(SelectChoice(sub_axes, SelectMode.EXCLUDE, inc_arms, exc_arms))

            if (
                custom_idxs
                and (DEFAULT_VAL,) * r not in t_proj
                and any(DEFAULT_VAL in b for b in t_proj)
            ):
                inc_arms, exc_arms = _collapse_wildcards(t_proj, f_proj)
                candidates.append(
                    SelectChoice(sub_axes, SelectMode.SCOPED_EXCLUDE, inc_arms, exc_arms)
                )

            for choice in candidates:
                num_arms = len(choice.include_arms) + len(choice.exclude_arms)
                cost = SelectCost(num_arms, choice.mode, r, axis_order)
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_choice = choice
    assert best_choice is not None
    return best_choice


class ConvertAttrNode:
    """Representation of target attributes.

    For example:

       inc = include_directories('common')
       srcs = files('common.c');
       if host_machine.system() == 'linux':
          inc += include_directories('linux')
          srcs += files('linux.c')
       elif host_machine.system == 'windows'
          inc += include_directories('windows')
          srcs += files('windows.c')

    If a build target uses both 'inc' and 'srcs', then it would
    have the 'inc'/'srcs' attributes.  These attributes would
    have a set of common values and conditional values.

    The conditionality is provided the platform-generated SelectInstances
    as well as the user-provided SelectInstances.
    """

    def __init__(self, attribute: ConvertAttr, no_sort: bool):
        self.attribute = attribute
        # When no_sort is True, preserve insertion order and duplicates using a list
        # instead of a sorted set.
        if no_sort:
            self.common_values: T.Union[T.List[str], T.Set[str]] = []
        else:
            self.common_values = set()
        self.value_points_by_config: T.Dict[str, PointsByConfig] = defaultdict(
            lambda: defaultdict(set)
        )
        self.select_nodes: T.List[SelectNode] = []

    def add_common_values(self, values: T.List[str]) -> None:
        if isinstance(self.common_values, list):
            if not self.common_values:
                self.common_values.extend(values)
        else:
            self.common_values.update(values)

    def add_conditional_values(self, label: ConfigPoint,
                               values: T.List[str]) -> None:  # fmt: skip
        for value in values:
            self.value_points_by_config[value][label.config].add(label.point)

    def consolidate_conditionals(self, universe: ConsolidationUniverse) -> None:
        """
        Runs on each attribute (e.g. `srcs`, `cflags`, etc) and simplifies raw data into the
        minimal build file representation:
        - If value is present across ALL configurations (e.g. every evaluated arch/os/custom_var
          combination) then mark it as common_value.
        - Otherwise - group values into SelectNode for Soong/Bazel (`select(...)` blocks).
        """
        self.select_nodes = []
        if not self.value_points_by_config:
            return

        # Set of all dimensions that appeared on any label added to this attribute node.
        # Example #1:
        #   cc_library srcs: {ARCH, OS, test_proj:perfetto, test_proj:platforms}
        # Example #2:
        #   filegroup srcs: {test_proj:perfetto, test_proj:platforms} (notice no OS/Arch)
        node_axes = {
            inst.select_id
            for by_cfg in self.value_points_by_config.values()
            for pts in by_cfg.values()
            for pt in pts
            for inst in pt
        }

        # Non-custom platform axes (Arch, OS) from node_axes
        # cc_library: (ARCH, OS)
        # filegroup: ()
        base_axes = tuple(
            sorted(ax for ax in node_axes if ax.select_kind in {SelectKind.ARCH, SelectKind.OS})
        )

        # Set of SelectKinds this attribute can actually select on (base_axes + CUSTOM)
        # cc_library: {ARCH, OS, CUSTOM}
        # filegroup: {CUSTOM}
        allowed_kinds = {ax.select_kind for ax in base_axes} | {SelectKind.CUSTOM}

        # Map of config_name to every SelectPoint (frozen set of arch/os/custom1/custom2/...)
        # evaluated during the whole run, stripped down to 'allowed_kinds'
        # cc_library:
        #  'android_cfg': { {arm64, android, custom1=default, custom2=valueX},
        #                   {arm64, android, custom1=valY, custom2=valueX}, ... },
        #  'linux_cfg': {...}
        # filegroup:
        #  strips ARCH/OS out of the recorded points so they match the CUSTOM-only points
        #  stored in the filegroup's value_points_by_config
        seen_by_cfg = {
            cfg: {
                frozenset(i for i in pt if i.select_id.select_kind in allowed_kinds) for pt in pts
            }
            for cfg, pts in universe.seen_by_config.items()
        }

        # Flat union of all points across all configs in seen_by_cfg
        # The full set of evaluated points used by _build_truth_table() to compute where a value
        # was absent
        all_seen = {pt for pts in seen_by_cfg.values() for pt in pts}

        # All custom variable SelectIds declared in the TOML ([[custom_variable]])
        # e.g. (test_proj:perfetto, test_proj:platforms)
        custom_ids = tuple(sorted(universe.custom_selects))

        unvaried_platforms: T.Dict[SelectId, T.FrozenSet[Branch]] = {}
        if base_axes:
            seen_maps = [{i.select_id: i.value for i in pt} for pt in all_seen]
            for c_id in custom_ids:
                by_plat: T.Dict[Branch, T.Set[str]] = defaultdict(set)
                for pt_map in seen_maps:
                    plat = tuple(pt_map.get(ax, DEFAULT_VAL) for ax in base_axes)
                    by_plat[plat].add(pt_map.get(c_id, DEFAULT_VAL))
                unvaried_platforms[c_id] = frozenset(
                    plat for plat, vals in by_plat.items() if vals == {DEFAULT_VAL}
                )

        # Include select() blocks (match: [vals], default: [])
        # if 'a.c' is on ("android",) and 'b.c' is on ("linux_glibc",), both have axes = (OS,)
        # include_nodes[(OS,)] = { ("android",): ["a.c"], ("linux_glibc",): ["b.c"] }
        # Emits: select(os(), { "android": ["a.c"], "linux_glibc": ["b.c"], default: [] })
        include_nodes: T.Dict[Axes, T.Dict[Branch, T.List[str]]] = defaultdict(
            lambda: defaultdict(list)
        )

        # Exclude and scoped-exclude select() blocks
        # Two files a.c and b.c that both get the same SelectChoice (EXCLUDE on (OS, platforms)
        # for ("android", "none")) map to the same key and emit one combined select(), whereas
        # a value with a different mode or arms gets its own select() block.
        exclude_nodes: T.Dict[SelectChoice, T.List[str]] = defaultdict(list)

        for value, by_cfg in self.value_points_by_config.items():
            if value in self.common_values:
                continue
            axes = base_axes + _find_relevant_custom_axes(by_cfg, seen_by_cfg, custom_ids)
            all_present = {pt for pts in by_cfg.values() for pt in pts}
            table = _build_truth_table(
                all_seen,
                all_present,
                axes,
                len(base_axes),
                universe.custom_selects,
                unvaried_platforms,
            )
            if table.is_universal:
                if isinstance(self.common_values, list):
                    if value not in self.common_values:
                        self.common_values.append(value)
                else:
                    self.common_values.add(value)
                continue

            choice = _find_best_select(table)
            if choice.mode is SelectMode.INCLUDE:
                for arm in choice.include_arms:
                    include_nodes[choice.axes][arm].append(value)
            else:
                exclude_nodes[choice].append(value)

        for sids in sorted(include_nodes):
            tuples_map = include_nodes[sids]
            select_tuples = [
                (list(vals), sorted(attr_vals))
                for vals, attr_vals in sorted(
                    tuples_map.items(), key=lambda kv: (kv[0].count(DEFAULT_VAL), kv[0])
                )
            ]
            select_tuples.append(([DEFAULT_VAL] * len(sids), []))
            self.select_nodes.append(SelectNode(list(sids), select_tuples))

        for choice in sorted(
            exclude_nodes, key=lambda c: (c.axes, c.mode, c.include_arms, c.exclude_arms)
        ):
            vals = sorted(exclude_nodes[choice])
            arms_map: T.Dict[Branch, T.List[str]] = {
                **{arm: vals for arm in choice.include_arms},
                **{arm: [] for arm in choice.exclude_arms},
            }
            select_tuples = [
                (list(arm), arm_vals)
                for arm, arm_vals in sorted(
                    arms_map.items(), key=lambda kv: (kv[0].count(DEFAULT_VAL), kv[0])
                )
            ]
            fallback_vals = vals if choice.mode is SelectMode.EXCLUDE else []
            select_tuples.append(([DEFAULT_VAL] * len(choice.axes), fallback_vals))
            self.select_nodes.append(SelectNode(list(choice.axes), select_tuples))

    def get_select_nodes(self) -> T.List[SelectNode]:
        return self.select_nodes

    def empty(self) -> bool:
        return bool(not self.common_values and not self.select_nodes)


# Determines the order in which ConvertTargets are emitted
class ConvertTargetType(IntEnum):
    FILEGROUP = 0
    PYTHON_BINARY = 1
    PYTHON_LIBRARY = 2
    CUSTOM_TARGET = 3
    CC_CUSTOM_TARGET = 4
    INCLUDE_DIRECTORY = 5
    FLAG = 6
    RUST_FLAG = 7
    STATIC_LIBRARY = 8
    SHARED_LIBRARY = 9
    EXECUTABLE = 10
    RUST_BINDGEN = 11
    RUST_PROC_MACRO = 12
    RUST_STATIC = 13
    RUST_DYNAMIC = 14
    RUST_EXECUTABLE = 15
    RUST_FFI_STATIC = 16
    RUST_FFI_SHARED = 17
    UNKNOWN = 18


class SoongTargetBlock(IntFlag):
    NONE = 0
    HOST_MULTILIB = 1
    ANDROID_MULTILIB = 2
    ANDROID_32_BIT = 4
    ANDROID_INSTALL = 8

    def has(self, flag: SoongTargetBlock) -> bool:
        return bool(self.value & flag.value)


class ConvertTarget:
    """Base class for all converted build targets"""

    def __init__(self, name: str, subdir: str):
        self.name = name
        self.subdir = subdir
        self.single_attributes: T.Dict[ConvertAttr, str] = {}
        self.attribute_nodes: T.Dict[ConvertAttr, ConvertAttrNode] = {}
        self.single_attributes[ConvertAttr.NAME] = f'"{name}"'
        self.target_type = ConvertTargetType.UNKNOWN
        self.soong_target_block: SoongTargetBlock = SoongTargetBlock.NONE
        self.platforms: T.Set[HermeticPlatformInstance] = set()
        self.flags: T.Dict[str, ConvertFlag] = {}

    def get_attribute_node(self, attribute: ConvertAttr,
                           no_sort: bool = False) -> ConvertAttrNode:  # fmt: skip
        if attribute not in self.attribute_nodes:
            self.attribute_nodes[attribute] = ConvertAttrNode(attribute, no_sort=no_sort)

        return self.attribute_nodes[attribute]

    def is_active_for_label(self, attribute: ConvertAttr,
                            label: ConfigPoint) -> bool:  # fmt: skip
        """Checks if a target has any values defined for the specific label."""
        attr_node = self.attribute_nodes.get(attribute)
        if not attr_node:
            return False

        # If it has common values, it's active for all labels
        if attr_node.common_values:
            return True

        # Check if the exact current label was used to add values
        for by_cfg in attr_node.value_points_by_config.values():
            if label.point in by_cfg.get(label.config, ()):
                return True
        return False

    def finish(self, universe: ConsolidationUniverse) -> None:
        for node in self.attribute_nodes.values():
            node.consolidate_conditionals(universe)

    def __lt__(self, other: ConvertTarget) -> bool:
        if self.target_type is not other.target_type:
            return self.target_type < other.target_type
        return self.name < other.name

    def emit(self) -> str:
        return ''


class ConvertFileGroup(ConvertTarget):
    def __init__(self, name: str, subdir: str):
        super().__init__(name, subdir)
        self.target_type = ConvertTargetType.FILEGROUP


class ConvertPythonBinary(ConvertTarget):
    def __init__(self, name: str, subdir: str):
        super().__init__(name, subdir)
        self.target_type = ConvertTargetType.PYTHON_BINARY


class ConvertCustomTarget(ConvertTarget):
    def __init__(self, name: str, subdir: str,
                 custom_target_instance: ConvertInstanceCustomTarget,
                 arch_variant: bool = False):  # fmt: skip
        super().__init__(name, subdir)
        self.cmd: str = ''
        self.instance = custom_target_instance
        self.target_type = (
            ConvertTargetType.CC_CUSTOM_TARGET if arch_variant else ConvertTargetType.CUSTOM_TARGET
        )


class ConvertFlag(ConvertTarget):
    def __init__(self, name: str, subdir: str, language: str, scope: FlagScope):
        super().__init__(name, subdir)
        self.language = language
        self.scope = scope
        if language == 'rust':
            self.target_type = ConvertTargetType.RUST_FLAG
        else:
            self.target_type = ConvertTargetType.FLAG


class ConvertIncludeDirectory(ConvertTarget):
    def __init__(self, name: str, subdir: str):
        super().__init__(name, subdir)
        self.target_type = ConvertTargetType.INCLUDE_DIRECTORY


class ConvertBuildTarget(ConvertTarget):
    def __init__(self, name: str, subdir: str, rust_abi: RustABI):
        super().__init__(name, subdir)
        self.rust_abi = rust_abi


class ConvertStaticLibrary(ConvertBuildTarget):
    def __init__(self, name: str, subdir: str, rust_abi: RustABI):
        super().__init__(name, subdir, rust_abi)
        if rust_abi is RustABI.RUST_STATIC:
            self.target_type = ConvertTargetType.RUST_STATIC
        elif rust_abi is RustABI.C:
            self.target_type = ConvertTargetType.RUST_FFI_STATIC
        else:
            self.target_type = ConvertTargetType.STATIC_LIBRARY


class ConvertSharedLibrary(ConvertBuildTarget):
    def __init__(self, name: str, subdir: str, rust_abi: RustABI):
        super().__init__(name, subdir, rust_abi)
        if rust_abi is RustABI.RUST_DYNAMIC:
            self.target_type = ConvertTargetType.RUST_DYNAMIC
        elif rust_abi is RustABI.C:
            self.target_type = ConvertTargetType.RUST_FFI_SHARED
        elif rust_abi is RustABI.PROC_MACRO:
            self.target_type = ConvertTargetType.RUST_PROC_MACRO
        else:
            self.target_type = ConvertTargetType.SHARED_LIBRARY


class ConvertExecutable(ConvertBuildTarget):
    def __init__(self, name: str, subdir: str, rust_abi: RustABI):
        super().__init__(name, subdir, rust_abi)
        if rust_abi is RustABI.BINARY:
            self.target_type = ConvertTargetType.RUST_EXECUTABLE
        else:
            self.target_type = ConvertTargetType.EXECUTABLE


class ConvertRustBindgen(ConvertTarget):
    def __init__(self, name: str, subdir: str):
        super().__init__(name, subdir)
        self.target_type = ConvertTargetType.RUST_BINDGEN

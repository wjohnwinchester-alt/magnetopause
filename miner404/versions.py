from __future__ import annotations

from dataclasses import dataclass

SOL = "gpt-6.2-sol"
ASTRA63 = "gpt-6.3-astra"


@dataclass(frozen=True)
class EditSlot:
    name: str
    base_id: int
    model: str
    effort: str
    in_cap: int
    out_cap: int
    gate_angles: tuple[int, ...]
    policy: str
    pair_mode: str
    max_blocks: int
    max_changed_lines: int
    mandatory: bool
    goal: str
    allow_full: bool = True


@dataclass(frozen=True)
class ReviewSpec:
    name: str = "C"
    base_id: int = 40
    model: str = SOL
    effort: str = "medium"
    in_cap: int = 9_000
    out_cap: int = 1_800


@dataclass(frozen=True)
class DraftSpec:
    start: str = "proportions"
    model: str = ASTRA63
    effort: str = "xhigh"
    base_id: int = 20
    in_cap: int = 11_000
    out_cap: int = 26_000
    retry_model: str = ASTRA63
    retry_effort: str = "high"
    retry_in_cap: int = 10_000
    retry_out_cap: int = 20_000


@dataclass(frozen=True)
class StagePlan:
    draft: DraftSpec
    mandatory_edits: tuple[EditSlot, ...]
    optional_edits: tuple[EditSlot, ...]
    master_edit: EditSlot | None = None
    master_fallback_edit: EditSlot | None = None
    review: ReviewSpec | None = ReviewSpec()
    compact_fallback: EditSlot | None = None
    enable_sighted_cascade: bool = True
    enable_pbr_roughness: bool = True
    sighted_m_floor: int = 9_500
    sighted_m_ceiling: int = 18_500
    enable_native_overview: bool = False
    enable_last_length: bool = False
    enable_pareto_u_rescue: bool = True
    enable_optical_pose: bool = False
    enable_roughness_pass: bool = False
    pose_solver: str = "gated_opt"
    optical_attempt_limit: int = 3
    working_ceiling: int = 2_910_000
    guarded_ceiling: int = 2_910_000
    enable_pose_check: bool = True
    pose_base_id: int = 800
    fill: float = 0.999
    render_cap: int = 78
    vote_model: str = SOL
    vote_effort: str = "high"
    vote_in_cap: int = 4_800
    vote_out_cap: int = 1_536
    t0_model: str = SOL
    t0_effort: str = "medium"
    t0_in_cap: int = 4_000
    t0_out_cap: int = 2_048
    repair_model: str = SOL
    repair_effort: str = "high"
    repair_in_cap: int = 24_000
    repair_out_cap: int = 6_500


S1_GOAL = (
    "Stage 1 (Silhouette, Proportions, Yaw, True Openings & Underside): Inspect all four side-by-side views and the "
    "360-degree gray grid against TARGET. Rebuild the largest structural or proportion mismatch together with all "
    "dependent part seats: outer contours, width:height:depth ratios at base/mid/top, horizontal yaw/handedness, real "
    "pierced through-openings, full-depth hollow crown bores/splines and unobstructed 15-deg gray-grid sightlines over "
    "surrounding rims, hollow vessel/housing wall thickness, solid contacts, and a closed underside."
)

S2_GOAL = (
    "Stage 2 (Material Separation, 3D Relief, Chamfers & Procedural Texture): Compare surface response across all four "
    "views against TARGET. Separate distinct materials, diffuse midtones, metalness/roughness, clearcoat, and pale "
    "refractive transmission (color >= #d8e4ec over real interiors). Model raised moldings, planar chamfers (bevelSeg=1 "
    "on machined/cut faces vs smooth fillets on curved shells), and coherent procedural grain/weave/patina textures "
    "(<= 256x256 with UVs) where evidenced."
)

S3_GOAL = (
    "Stage 3 (Junctions, Exact Counts, Recessed Sightlines & Gray-Grid Contrast): Resolve the highest-impact remaining "
    "construction or detail mismatch. Verify exact counts and spacing of repeated parts and negative spaces, tight "
    "junctions, +-30 deg oblique sightlines into recesses or behind glass, crisp seam/rim contrast against #808080 "
    "mid-gray, and clearly legible markings or lettering supported by TARGET."
)

M4_GOAL = (
    "Stage 4 (Master Integral Audit & Sub-Assembly Upgrade): Perform a fresh holistic audit of the survivor against "
    "TARGET, prioritizing the highest-penalty views. Rebuild complete mismatched helper assemblies and their joins "
    "together where needed to fix any remaining geometry, profile, optical interior, or finish discrepancy while keeping "
    "every strong view, verified count, locked text, and coordinate support intact. Use <<< SKIP >>> to replace "
    "mismatched helpers concisely (keep total new replacement code <= 380 lines) so the response completes cleanly "
    "within budget."
)

S4_FALLBACK_GOAL = M4_GOAL

S5_GOAL = (
    "Stage 5 (Final High-Penalty View Polish): Inspect the survivor's remaining highest-penalty views side-by-side with "
    "TARGET. Apply one clean, high-precision multi-block upgrade resolving the clearest remaining visible mismatch "
    "without disturbing strong views or locked features, or output NO_CHANGE if no clear improvement remains."
)

S1_SLOT = EditSlot(
    name="S1",
    base_id=100,
    model=SOL,
    effort="xhigh",
    in_cap=37_000,
    out_cap=14_500,
    gate_angles=(0, 1, 2, 3),
    policy="upgrade",
    pair_mode="review",
    max_blocks=24,
    max_changed_lines=0,
    mandatory=True,
    goal=S1_GOAL,
    allow_full=True,
)

S2_SLOT = EditSlot(
    name="S2",
    base_id=200,
    model=SOL,
    effort="xhigh",
    in_cap=37_000,
    out_cap=14_500,
    gate_angles=(0, 1, 2, 3),
    policy="upgrade",
    pair_mode="worst2",
    max_blocks=24,
    max_changed_lines=0,
    mandatory=True,
    goal=S2_GOAL,
    allow_full=True,
)

S3_SLOT = EditSlot(
    name="S3",
    base_id=300,
    model=SOL,
    effort="xhigh",
    in_cap=37_000,
    out_cap=14_500,
    gate_angles=(0, 1, 2, 3),
    policy="upgrade",
    pair_mode="worst2",
    max_blocks=24,
    max_changed_lines=0,
    mandatory=True,
    goal=S3_GOAL,
    allow_full=True,
)

S4_FALLBACK_SLOT = EditSlot(
    name="S4",
    base_id=400,
    model=SOL,
    effort="xhigh",
    in_cap=37_000,
    out_cap=14_500,
    gate_angles=(0, 1, 2, 3),
    policy="upgrade",
    pair_mode="worst2",
    max_blocks=24,
    max_changed_lines=0,
    mandatory=False,
    goal=S4_FALLBACK_GOAL,
    allow_full=True,
)

M4_SLOT = EditSlot(
    name="M4",
    base_id=600,
    model=ASTRA63,
    effort="high",
    in_cap=37_000,
    out_cap=18_500,
    gate_angles=(0, 1, 2, 3),
    policy="upgrade",
    pair_mode="worst2",
    max_blocks=24,
    max_changed_lines=0,
    mandatory=False,
    goal=M4_GOAL,
    allow_full=False,
)

S5_SLOT = EditSlot(
    name="S5",
    base_id=500,
    model=SOL,
    effort="xhigh",
    in_cap=37_000,
    out_cap=14_500,
    gate_angles=(0, 1, 2, 3),
    policy="upgrade",
    pair_mode="worst2",
    max_blocks=16,
    max_changed_lines=0,
    mandatory=False,
    goal=S5_GOAL,
    allow_full=False,
)

ACTIVE_PLAN = StagePlan(
    draft=DraftSpec(),
    review=ReviewSpec(),
    mandatory_edits=(S1_SLOT, S2_SLOT, S3_SLOT),
    optional_edits=(S5_SLOT,),
    master_edit=M4_SLOT,
    master_fallback_edit=S4_FALLBACK_SLOT,
    compact_fallback=None,
    enable_sighted_cascade=True,
    enable_pbr_roughness=True,
    sighted_m_floor=9_500,
    sighted_m_ceiling=18_500,
    enable_native_overview=False,
    enable_last_length=False,
    enable_pareto_u_rescue=True,
    enable_optical_pose=False,
    enable_roughness_pass=False,
    pose_solver="gated_opt",
    working_ceiling=2_910_000,
    guarded_ceiling=2_910_000,
    enable_pose_check=True,
    pose_base_id=800,
    fill=0.999,
    render_cap=78,
    vote_out_cap=1_536,
)

import pandas as pd
import numpy as np

# Renaming columns

FROM_NL_TO_CODE = {
    'Authors': 'authors', 
    'Title': 'title', 
    'Publication year': 'year', 
    'Included/Excluded': 'inclusion',
    'Paper type': 'paper_type',
    'Attachment to the publication (indicates that on the gecco proceedings, you can find the attachments)': 'supplementary_material',
    'working link': 'working_link',
    'Paper meta level Best paper nominee': 'best_paper_nomination', 
    'Best paper': 'best_paper',
    'Author affiliation': 'affiliation', 
    'Methodology Pseudocode': 'pseudocode',
    'COP natural language desc': 'cop_nl_desc',
    'COP mathematical formulation': 'cop_math_form',
    'Experimental Setup Hardware /OS': 'machine', 
    'Tuning instances': 'tuning_instances',
    'Testing instances': 'test_instances', 
    'Artifacts provided': 'artifact_1',
    'Baseline (algorithm) documented': 'baseline_documented', 
    'Parameter setting': 'parameter_setting',
    'Tuning tool used': 'parameter_tuning_tool',
    'Tuning parameter ranges': 'parameter_ranges', 
    'Tuning budget': 'parameter_budget', 
    'Final tuned parameter': 'parameter_final_value',
    'Tuning seed': 'parameter_seed', 
    'Final runs seeds': 'final_runs_seed', 
    'Number of repetitions': 'number_repetitions',
    'Results Metric definitions': 'metric_definition', 
    'Aggregated statistics': 'aggr_results',
    'Aggregated statistics (timing)': 'aggr_timing', 
    'Statistical test used': 'stat_test',
    'Significance level explicetly reported': 'stat_significance', 
    'Multiple testing correction': 'stat_multipl_test',
    'Artifacts Available': 'artifact', 
    'Availability (persistent)': 'artifact_persistent', 
    'Algorithm code': 'algorithm_code',
    'Preprocessing / Postprocessing code': 'processing_code', 
    'Analysis code': 'analysis_code',
    'Raw results (objective)': 'raw_results_obj', 
    'Raw results (solutions)': 'raw_results_solutions',
    'Raw results (time)': 'raw_results_time', 
    'Functional (documentation)': 'functional_documentation',
    'Functional (consistency)': 'functional_consistency', 
    'Functional (completeness)': 'functional_completeness',
    'Functional (exercisable)': 'functional_exercisable', 
    'Reusable':'reusable',
    'Reproducibility':'reproducibility'
}

ITEM_LABELS = {
    "pseudocode": "Algorithm pseudocode",
    "cop_nl_desc": "Problem desc. (nat. lang.)",
    "cop_math_form": "Problem formulation (math.)",
    "machine": "Hardware / machine desc.",
    "tuning_instances": "Tuning instances specified",
    "test_instances": "Test instances specified",
    "baseline_documented": "Baselines documented",
    "parameter_tuning_tool": "Parameter tuning tool",
    "parameter_ranges": "Parameter ranges",
    "parameter_budget": "Tuning budget",
    "parameter_final_value": "Final parameter values",
    "parameter_seed": "Tuning random seed",
    "final_runs_seed": "Evaluation random seed",
    "number_repetitions": "Number of runs",
    "metric_definition": "Evaluation metric defined",
    "aggr_results": "Aggregated results",
    "aggr_timing": "Aggregated timing info",
    "stat_test": "Statistical test",
    "stat_significance": "Significance level",
    "stat_multipl_test": "Multiple-testing correction",
    "artifact": "Artifact provided",
    "working_link": "Artifact link accessible",
    "artifact_persistent": "Persistent artifact link",
    "algorithm_code": "Algorithm source code",
    "processing_code": "Data processing code",
    "analysis_code": "Analysis / plotting code",
    "raw_results_obj": "Raw objective values",
    "raw_results_solutions": "Raw solution data",
    "raw_results_time": "Raw execution times",
    "functional_documentation": "Artifact documentation",
    "functional_consistency": "Artifact consistency",
    "functional_completeness": "Artifact completeness",
    "functional_exercisable": "Artifact executable",
    "reusable": "Artifact reusable",
    'reproducibility':'Artifact reproducible',
    "supplementary_material":'Supplementary material'
}


# Paper checker methods

EXCEPTIONS = {
    "artifact": {
        "Theory": True,
    },
    "artifact_No":{
        "Comparing communities of optima with funnels in combinatorial fitness landscapes",
        "Fitness comparison by statistical testing in construction of SAT-based guess-and-determine cryptographic attacks"
    },
    "parameter_setting_exceptions": {
        "Understanding the cost of fitness evaluation for subset selection: Markov chain analysis of stochastic local search",
        "New Knowledge about the Elementary Landscape Decomposition for Solving the Quadratic Assignment Problem",
        "Superior Genetic Algorithms for the Target Set Selection Problem Based on Power-Law Parameter Choices and Simple Greedy Heuristics",
        # NA chosen by the assessor: parameters taken from a related version
        "A Granular Ball–Ant Colony Optimization Framework Enhanced by Variable Neighborhood Search for the Multi-Depot Half-Open Time-Dependent EVRP",
    }
}

def norm(x):
    if pd.isna(x):
        return None
    if isinstance(x, str):
        x = x.strip().lower()
        if x in {"yes", "y"}:
            return "Yes"
        if x in {"no", "n"}:
            return "No"
    return x

def assert_equal_or_both_na(title, field_a, field_b, a, b):
    a_na = a is None
    b_na = b is None

    if a_na != b_na or a != b:
        raise ValueError(
            f"Paper '{title}' mismatch: {field_a}={a}, {field_b}={b}"
        )

def assert_all_na_if(title, condition, fields, paper):
    if condition:
        for f in fields:
            if norm(paper.get(f)) is not None:
                raise ValueError(
                    f"Paper '{title}' invalid: {f} must be NA when condition holds"
                )

def assert_all_yes_if(title, condition, fields, paper):
    if condition:
        for f in fields:
            if norm(paper.get(f)) != "Yes":
                raise ValueError(
                    f"Paper '{title}' invalid: {f} must be Yes when condition holds"
                )

def check_paper(paper):
    title = paper.get("title", "<unknown>")
    paper_type = paper.get("paper_type", "")

    # Artifact consistency
    a1 = norm(paper.get("artifact_1"))
    a2 = norm(paper.get("artifact"))

    if not ("Theory" in paper_type and a1 is None and a2 is None):
        assert_equal_or_both_na(title, "artifact_1", "artifact", a1, a2)

    # Artifact implies related fields
    artifact_related = [
        'artifact_persistent', 'algorithm_code', 'processing_code',
        'analysis_code', 'raw_results_obj', 'raw_results_solutions',
        'raw_results_time', 'functional_documentation',
        'functional_consistency', 'functional_completeness',
        'functional_exercisable', 'reusable', 'reproducibility'
    ]

    assert_all_na_if(title, a2 is None, artifact_related, paper)
    
    if title not in EXCEPTIONS["artifact_No"]:
        assert_all_na_if(title, a2 == "No", artifact_related, paper)

    # Reusability logic
    reusable = norm(paper.get("reusable"))

    functional_fields = [
        'functional_documentation',
        'functional_consistency',
        'functional_completeness',
        'functional_exercisable'
    ]

    assert_all_yes_if(title, reusable == "Yes", functional_fields, paper)

    # Statistical tests 
    stat_test = norm(paper.get("stat_test"))
    stat_fields = ['stat_significance', 'stat_multipl_test']

    assert_all_na_if(title, stat_test in {None, "No"}, stat_fields, paper)  # no statistical test: nothing to report

    # Parameter setting
    param_setting = paper.get("parameter_setting")
    param_fields = ['parameter_ranges', 'parameter_budget', 'parameter_final_value', 'parameter_seed']
    tuning_tool = norm(paper.get("parameter_tuning_tool"))

    if title not in EXCEPTIONS["parameter_setting_exceptions"]:

        if param_setting == "Manual" and tuning_tool in {"Yes", "No"}:
            raise ValueError(
                f"Paper '{title}' invalid: Manual setting but tuning tool declared"
            )

        if param_setting == "Automated" and tuning_tool is None:
            raise ValueError(
                f"Paper '{title}' invalid: Automated setting but no tuning tool"
            )

        if param_setting in {"Manual", "Automated"}:
            for f in param_fields:
                if norm(paper.get(f)) is None:
                    raise ValueError(
                        f"Paper '{title}' invalid: {f} missing for parameter_setting={param_setting}"
                    )

        if param_setting is None:
            for f in param_fields:
                if norm(paper.get(f)) is not None:
                    raise ValueError(
                        f"Paper '{title}' invalid: {f} present but parameter_setting is NA"
                    )
    return True

# Colors for figures
#
# Palette: pale, four mid colors (blue, lavender, pink, green), violet, ink. The mid colors look alike
# under color blindness: assign colors by role, never two mid colors side by side (except blue/green).

PALE = "#DDE6F3"
BLUE = "#7FA4C8"
LAVENDER = "#B59BC8"
PINK = "#D08AB6"
GREEN = "#8FB79B"
VIOLET = "#6A5A8F"
INK = "#3F345B"

# Neutrals (not in the palette): with seven categories the palette alone
# cannot keep neighbours apart.
GRAY = "#7A7A7A"
LIGHT_GRAY = "#F0F0F0"
TEXT = "#262626"
FRAME = "#444444"
GRID = "#cccccc"

# Roles
# BLUE at 50% on white: the color of a single POINTS marker (alpha 0.5) in the
# strip plots, so that bars and points read as the same color.
BLUE_TINT = "#BFD2E4"
BAR_FILL = BLUE_TINT   # single-series bars...
BAR_EDGE = VIOLET      # ...outlined, because the fill is too light on white
LINE = VIOLET          # main data line / markers (6.0:1 on white)
REFERENCE = INK        # mean, median and other reference lines (11.3:1)
ACCENT = PINK          # a second, contrasting line next to REFERENCE
POINTS = BLUE          # individual observations (strip plots)
# Two series side by side (e.g. human vs LLM). Apart under color blindness too
# (dE >= 19.9); the outline keeps PAIR_SECOND visible on white.
PAIR_FIRST = VIOLET
PAIR_SECOND = BLUE

# Sequential ramp for magnitudes (heatmaps): lightness is monotone,
# 0.92 -> 0.71 -> 0.51 -> 0.36.
SEQUENTIAL = [PALE, BLUE, VIOLET, INK]
# Second ramp, for a magnitude shown next to SEQUENTIAL that must read as a
# different quantity: pink tint (PINK at 15% on white) -> PINK -> INK,
# lightness 0.96 -> 0.72 -> 0.36.
PINK_TINT = "#F8EDF4"
SEQUENTIAL_PINK = [PINK_TINT, PINK, INK]

# Artifact modalities, in stacking order. Every pair of neighbours is
# >= 15 dE apart for normal vision and >= 11.5 under protanopia/deuteranopia.
MODALITY_COLORS = {
    "code+data": INK,
    "code-only": VIOLET,
    "data-only": GREEN,
    "pdf-only": PALE,
    "unspecified": GRAY,
    "link-not-working": PINK,
    "none": LIGHT_GRAY,
}


def sequential_cmap(colors=None, name="extension"):
    """Colormap from a ramp (default: SEQUENTIAL)."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, colors or SEQUENTIAL)


def save_figure(fig, name, folder="results/figures", pad=0.1):
    """Save `fig` as <folder>/<name>.pdf (for the paper) and a 300-dpi PNG, with `pad` inches of margin.

    The PDF gets no creation date, so that re-running the code gives the same bytes.
    """
    from pathlib import Path
    path = Path(folder) / f"{name}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=pad, metadata={"CreationDate": None})
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=pad)


def contrast_heatmap_text(ax):
    """Color each annotation of a seaborn heatmap by contrast with its cell."""
    from matplotlib.colors import to_hex
    for text, face in zip(ax.texts, ax.collections[0].get_facecolors()):
        text.set_color(text_on(to_hex(face)))


def text_on(fill):
    """Black or white, whichever has the higher contrast on `fill`."""
    def lum(h):
        c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    l = lum(fill)
    return "white" if (1.05 / (l + 0.05)) > ((l + 0.05) / 0.05) else "black"

# Analysis methods

COMPLETENESS = [
    'supplementary_material',
    'pseudocode',
    'cop_nl_desc',
    'cop_math_form',
    'machine',
    'tuning_instances',
    'test_instances',
    'baseline_documented',
    'parameter_tuning_tool',
    'parameter_ranges',
    'parameter_budget',
    'parameter_final_value',
    'parameter_seed',
    'final_runs_seed',
    'number_repetitions',
    'metric_definition',
    'aggr_results',
    'aggr_timing',
    'stat_test',
    'stat_significance',
    'stat_multipl_test',
    'artifact',
    'working_link',
    'artifact_persistent',
    'algorithm_code',
    'processing_code',
    'analysis_code',
    'raw_results_obj',
    'raw_results_solutions',
    'raw_results_time',
    'functional_documentation',
    'functional_consistency',
    'functional_completeness',
    'functional_exercisable',
    'reusable',
    'reproducibility'
]

def compute_completeness(row):
    values = row[COMPLETENESS]

    yes = (values == "Yes").sum()
    no  = (values == "No").sum()

    denom = yes + no
    if denom == 0:
        return np.nan  # or 0, but nan is safer
    return yes / denom


# Completeness items split by dimension (Table 1): D1-D4 are reported in the paper, D5 are the artifacts
COMPLETENESS_D5 = [
    "artifact", "working_link", "artifact_persistent",
    "algorithm_code", "processing_code", "analysis_code",
    "raw_results_obj", "raw_results_solutions", "raw_results_time",
    "functional_documentation", "functional_consistency",
    "functional_completeness", "functional_exercisable",
    "reusable", "reproducibility",
]
COMPLETENESS_D1_D4 = [c for c in COMPLETENESS if c not in COMPLETENESS_D5]
assert set(COMPLETENESS_D5) <= set(COMPLETENESS)
assert len(COMPLETENESS_D1_D4) == 21 and len(COMPLETENESS_D5) == 15


# RECAP (LLM) runs. Each model has one folder per batch of papers; the 2026
# folders also hold TELO papers, which have no human assessment.

RECAP_DIR = "data/04-recap"
RECAP_RUNS = {
    "gpt5nano": ["gecco_2016-2025_gpt5nano_original", "telo_gecco2026_gpt5nano_cloud"],
    "qwen27b": ["gecco_2016-2025_qwen27b_local", "telo_gecco2026_qwen27b_local"],
}

RECAP_MODEL_NAMES = {"gpt5nano": "GPT-5 nano", "qwen27b": "Qwen3.8-27B"}
# Title in the RECAP checklists -> title in the human assessment
RECAP_TITLE_ALIASES = {
    "GRASP-RVND Metaheuristic for the Traveling Salesman Problem with Drone Launch Station Location":
        "GRASP-RVND Metaheuristic for Traveling Salesman Problem with Drone Launch Station Location",
    "Minimizing Restacks in Load-Unload-Ordered Rectangular Packing via Generational Sequence Pair":
        "Minimizing restacks in load-unload-ordered rectangular packing via Generational Sequence Pair",
}
HUMAN_CSV = "data/01-gecco-human-assessment.csv"


def load_human_with_sheet_headers(max_year=None):
    """Consolidated human assessment, with the column names of the original
    2016-2025 sheet ('Title', 'Artifacts Available', ...) and unparsed cells
    ('' = empty), as expected by the RECAP scoring code."""
    df = pd.read_csv(HUMAN_CSV, header=0, keep_default_na=False)
    if max_year is not None:
        df = df[df["year"] <= max_year]
    df = df[df["inclusion"] == "Included"]
    return df.rename(columns={v: k for k, v in FROM_NL_TO_CODE.items()})


def _recap_files(run, corrected):
    """The checklist files of a run, by file name; with `corrected`, the rerun replaces the original files."""
    from pathlib import Path
    files = {p.name: p for p in (Path(RECAP_DIR) / run / "filled_checklists").glob("*.json")}
    return [files[name] for name in sorted(files)]


def load_recap_checklists(model, titles, corrected=True):
    """All the checklists of `model`, keyed by human-assessment title and
    restricted to `titles`. Returns (checklists, dropped titles).
    `corrected=False` gives the checklists as they were before the rerun (GECCO paper)."""
    import json
    checklists, dropped = {}, []
    titles = set(titles)
    for run in RECAP_RUNS[model]:
        for path in _recap_files(run, corrected):
            with open(path) as f:
                for title, checklist in json.load(f).items():
                    title = RECAP_TITLE_ALIASES.get(title, title).strip()
                    if title not in titles:
                        dropped.append(title)
                        continue
                    if title in checklists:
                        raise ValueError(f"{model}: two checklists for '{title}'")
                    checklists[title] = checklist
    return checklists, dropped


def load_recap_skipped(model, corrected=True):
    """Papers whose checklist is partial: the repository is over RECAP's token limit,
    so the artifact section is incomplete (a complete one has 14 fields)."""
    import json
    from pathlib import Path
    skipped = set()
    for run in RECAP_RUNS[model]:
        for path in _recap_files(run, corrected):
            for title, checklist in json.loads(Path(path).read_text()).items():
                if len(checklist.get("artifacts", {})) < 14:
                    skipped.add(RECAP_TITLE_ALIASES.get(title, title).strip())
    return skipped
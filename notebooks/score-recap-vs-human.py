import json
import pandas as pd
from pathlib import Path
from collections import defaultdict
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import FuncFormatter, MultipleLocator
import matplotlib.gridspec as gridspec

import click

import utils

plt.rcParams['ps.fonttype'] = 42 # required by GECCO submission instructions
plt.rcParams['pdf.fonttype'] = 42 # required by GECCO submission instructions

VIZ_OUTPUT_DIR = None  # set for each model in score_model

# Mapping from JSON field names (left) to CSV column names (right)
FIELD_MAPPING = {
    # paper_meta
    "author_affiliations": "Author affiliation",
    "best_paper_candidate": "Paper meta level Best paper nominee",
    "best_paper": "Best paper",

    # methodology
    "pseudocode": "Methodology Pseudocode",
    "cop_natural_language_description": "COP natural language desc",
    "cop_mathematical_formulation": "COP mathematical formulation",

    # experimental_setup
    "hardware_os_present": "Experimental Setup Hardware /OS",
    "training_instances": "Tuning instances",
    "testing_instances": "Testing instances",
    "artifacts_provided": "Artifacts provided",
    "baselines_documented": "Baseline (algorithm) documented",
    "tuning_tool_used": "Tuning tool used",
    "tuning_parameter_ranges": "Tuning parameter ranges",
    "tuning_budget": "Tuning budget",
    "final_tuned_parameters": "Final tuned parameter",
    "tuning_seed": "Tuning seed",
    "final_run_seeds": "Final runs seeds",
    "number_of_repetitions": "Number of repetitions",
    "parameter_setting": "Parameter setting",

    # results
    "metric_definitions": "Results Metric definitions",
    "aggregated_statistics": "Aggregated statistics",
    "aggregated_statistics_timing": "Aggregated statistics (timing)",
    "statistical_test_used": "Statistical test used",
    "significance_level_reported": "Significance level explicetly reported",
    "multiple_testing_correction": "Multiple testing correction",

    # artifacts
    "availability": "Artifacts Available",    
    "availability_persistent": "Availability (persistent)",
    "algorithm_code": "Algorithm code",
    "pre_post_processing_code": "Preprocessing / Postprocessing code",
    "analysis_code": "Analysis code",
    "raw_results_objective": "Raw results (objective)",
    "raw_results_solutions": "Raw results (solutions)",
    "raw_results_time": "Raw results (time)",
    "functional_documentation": "Functional (documentation)",
    "functional_consistency": "Functional (consistency)",
    "functional_completeness": "Functional (completeness)",
    "functional_exercisable": "Functional (exercisable)",
    "reusable": "Reusable",
    "reproducibility": "Reproducibility",
}

# Mapping from JSON field names to human-readable labels for visualizations
FIELD_DISPLAY_NAMES = {
    # paper_meta
    "author_affiliations": "Author Affiliation",
    "best_paper_candidate": "Best Paper Nominee",
    "best_paper": "Best Paper",

    # methodology
    "pseudocode": "Pseudocode",
    "cop_natural_language_description": "COP Natural Language Desc",
    "cop_mathematical_formulation": "COP Mathematical Formulation",

    # experimental_setup
    "hardware_os_present": "Hardware/OS",
    "training_instances": "Training Instances",
    "testing_instances": "Testing Instances",
    "artifacts_provided": "Artifacts Provided",
    "baselines_documented": "Baselines Documented",
    "tuning_tool_used": "Tuning Tool Used",
    "tuning_parameter_ranges": "Tuning Parameter Ranges",
    "tuning_budget": "Tuning Budget",
    "final_tuned_parameters": "Final Tuned Parameters",
    "tuning_seed": "Tuning Seed",
    "final_run_seeds": "Final Run Seeds",
    "number_of_repetitions": "Number of Repetitions",
    "parameter_setting": "Parameter Setting",

    # results
    "metric_definitions": "Metric Definitions",
    "aggregated_statistics": "Aggregated Statistics",
    "aggregated_statistics_timing": "Aggregated Statistics (Timing)",
    "statistical_test_used": "Statistical Test Used",
    "significance_level_reported": "Significance Level Reported",
    "multiple_testing_correction": "Multiple Testing Correction",

    # artifacts
    "availability": "Availability",
    "availability_persistent": "Availability (Persistent)",
    "algorithm_code": "Algorithm Code",
    "pre_post_processing_code": "Pre/Post Processing Code",
    "analysis_code": "Analysis Code",
    "raw_results_objective": "Raw Results (Objective)",
    "raw_results_solutions": "Raw Results (Solutions)",
    "raw_results_time": "Raw Results (Time)",
    "functional_documentation": "Functional (Documentation)",
    "functional_consistency": "Functional (Consistency)",
    "functional_completeness": "Functional (Completeness)",
    "functional_exercisable": "Functional (Exercisable)",
    "reusable": "Reusable",
    "reproducibility": "Reproducibility",
}

# Category display names
CATEGORY_DISPLAY_NAMES = {
    "paper_meta": "Paper Meta",
    "methodology": "Methodology",
    "experimental_setup": "Experimental Setup",
    "results": "Results",
    "artifacts": "Artifacts",
}

# Fields that do NOT use Y/N/NA values (excluded from error heatmap)
NON_YN_NA_FIELDS = {
    "author_affiliations",  # Academic | Industry | Mixed | Not stated
    "parameter_setting",  # Manual | Automated | NA
    "hardware_os_description",  # Free text
    "aggregated_statistics_timing_description",  # Free text
}

# Mapping from JSON field names to categories
CATEGORY_MAPPING = {
    # paper_meta
    "author_affiliations": "paper_meta",
    "best_paper_candidate": "paper_meta",
    "best_paper": "paper_meta",

    # methodology
    "pseudocode": "methodology",
    "cop_natural_language_description": "methodology",
    "cop_mathematical_formulation": "methodology",

    # experimental_setup
    "hardware_os_present": "experimental_setup",
    "training_instances": "experimental_setup",
    "testing_instances": "experimental_setup",
    "artifacts_provided": "experimental_setup",
    "baselines_documented": "experimental_setup",
    "tuning_tool_used": "experimental_setup",
    "tuning_parameter_ranges": "experimental_setup",
    "tuning_budget": "experimental_setup",
    "final_tuned_parameters": "experimental_setup",
    "tuning_seed": "experimental_setup",
    "final_run_seeds": "experimental_setup",
    "number_of_repetitions": "experimental_setup",
    "parameter_setting": "experimental_setup",

    # results
    "metric_definitions": "results",
    "aggregated_statistics": "results",
    "aggregated_statistics_timing": "results",
    "statistical_test_used": "results",
    "significance_level_reported": "results",
    "multiple_testing_correction": "results",

    # artifacts
    "availability": "artifacts",
    "availability_persistent": "artifacts",
    "algorithm_code": "artifacts",
    "pre_post_processing_code": "artifacts",
    "analysis_code": "artifacts",
    "raw_results_objective": "artifacts",
    "raw_results_solutions": "artifacts",
    "raw_results_time": "artifacts",
    "functional_documentation": "artifacts",
    "functional_consistency": "artifacts",
    "functional_completeness": "artifacts",
    "functional_exercisable": "artifacts",
    "reusable": "artifacts",
    "reproducibility": "artifacts"
}

# Value normalization mapping, left input right output
VALUE_NORMALIZE = {
    "Y": "Y",
    "N": "N",
    "NA": "NA",
    "Yes": "Y",
    "No": "N",
    "n/a": "NA",
    "N/A": "NA",
    "Academic": "Academic",
    "Industry": "Industry",
    "Mixed": "Mixed",
    "Not stated": "Not stated",
    "Manual": "Manual",
    "Automated": "Automated",
}


def normalize_value(value):
    """Normalize a value for comparison."""
    if pd.isna(value) or value is None:
        return "NA"  # Changed from: return None
    value_str = str(value).strip()
    if value_str == '':
        return "NA"  # Changed from: return None
    return VALUE_NORMALIZE.get(value_str, value_str)


def get_field_display_name(field_name):
    """Get human-readable display name for a field."""
    return FIELD_DISPLAY_NAMES.get(field_name, field_name)


def get_category_display_name(category_name):
    """Get human-readable display name for a category."""
    return CATEGORY_DISPLAY_NAMES.get(category_name, category_name)


def calculate_cohens_kappa(confusion_matrix, labels):
    """
    Calculate Cohen's Kappa from a confusion matrix.

    Kappa = (Po - Pe) / (1 - Pe)
    where Po = observed agreement, Pe = expected agreement by chance
    """
    # total number of predictions
    total = sum(sum(row.values()) for row in confusion_matrix.values())

    if total == 0:
        return 0.0

    # Observed agreement (Po)
    po = sum(confusion_matrix.get(label, {}).get(label, 0) for label in labels) / total

    # Expected agreement (Pe)
    pe = 0.0
    for label in labels:
        # Row sum (predictions)
        row_sum = sum(confusion_matrix.get(label, {}).values())
        # Column sum (manual assessment)
        col_sum = sum(confusion_matrix.get(l, {}).get(label, 0) for l in labels)
        pe += (row_sum / total) * (col_sum / total)

    # handle division by 0 edge case
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0

    kappa = (po - pe) / (1 - pe)
    return kappa


def calculate_per_paper_accuracy(all_results):
    """Calculate accuracy for each paper."""
    paper_accuracies = {}

    for paper_title, results in all_results.items():
        if "error" in results:
            continue

        correct = results["correct"]
        incorrect = results["incorrect"]
        total = correct + incorrect

        if total > 0:
            accuracy = correct / total
            paper_accuracies[paper_title] = {
                "accuracy": accuracy,
                "correct": correct,
                "incorrect": incorrect,
                "total": total,
                "year": results.get("year")
            }

    return paper_accuracies


# Scored only in the GECCO setup (gecco_fields=True). The human "Artifacts provided" always equals
# "Artifacts Available", so artifacts_provided would score the same human answer as availability twice.
GECCO_ONLY_FIELDS = {"artifacts_provided"}


def evaluate_paper(prediction, ground_truth_row, gecco_fields=False):
    """Evaluate a single paper's predictions against manual assessment."""
    results = {
        "correct": 0,
        "incorrect": 0,
        "missing_prediction": 0,
        "missing_ground_truth": 0,
        "details": [],
        "pairs": [],  # (predicted, manual_assessment) pairs for metrics
        "year": None,
    }

    # Extract year from manual assessment
    year = ground_truth_row.get("Publication year")
    if not pd.isna(year):
        results["year"] = int(year) if isinstance(year, (int, float)) else year

    # Flatten prediction structure to not be nested but but just field = value
    pred_flat = {}
    for category_name, category_data in prediction.items():
        for field_name, field_data in category_data.items():
            pred_value = field_data.get("value") if isinstance(field_data, dict) else field_data
            pred_flat[field_name] = pred_value

    # Compare each field
    for json_field, csv_column in FIELD_MAPPING.items():
        if json_field in GECCO_ONLY_FIELDS and not gecco_fields:
            continue
        pred_value = normalize_value(pred_flat.get(json_field))
        gt_value = normalize_value(ground_truth_row.get(csv_column))

        detail = {
            "field": json_field,
            "csv_column": csv_column,
            "predicted": pred_value,
            "ground_truth": gt_value,
            "category": CATEGORY_MAPPING.get(json_field, "unknown"),
        }

        if pred_value is None:
            detail["status"] = "missing_prediction"
            results["missing_prediction"] += 1
        elif gt_value is None:
            detail["status"] = "missing_ground_truth"
            results["missing_ground_truth"] += 1
        elif pred_value == gt_value:
            detail["status"] = "correct"
            results["correct"] += 1
            results["pairs"].append((pred_value, gt_value))
        else:
            detail["status"] = "incorrect"
            results["incorrect"] += 1
            results["pairs"].append((pred_value, gt_value))

        results["details"].append(detail)

    return results


def evaluate_all(predictions, ground_truth, gecco_fields=False):
    """Evaluate all predictions against manual assessment (gecco_fields: also GECCO_ONLY_FIELDS)."""
    all_results = {}
    all_pairs = []  # All (predicted, manual_assessment) pairs
    field_pairs = defaultdict(list)  # Per-field pairs
    category_pairs = defaultdict(list)  # Per-category pairs
    year_pairs = defaultdict(list)  # Per-year pairs

    summary = {
        "total_papers": 0,
        "papers_found": 0,
        "papers_not_found": 0,
        "total_correct": 0,
        "total_incorrect": 0,
        "total_missing_prediction": 0,
        "total_missing_ground_truth": 0,
    }

    # get the total amount of papers analyzed
    for paper_title, prediction in predictions.items():
        summary["total_papers"] += 1

        # if papers are not found
        if paper_title not in ground_truth:
            summary["papers_not_found"] += 1
            all_results[paper_title] = {"error": "Paper not found in manual assessment"}
            continue

        summary["papers_found"] += 1
        gt_row = ground_truth[paper_title]
        paper_results = evaluate_paper(prediction, gt_row, gecco_fields)

        # count across all papers for the summary statistics
        summary["total_correct"] += paper_results["correct"]
        summary["total_incorrect"] += paper_results["incorrect"]
        summary["total_missing_prediction"] += paper_results["missing_prediction"]
        summary["total_missing_ground_truth"] += paper_results["missing_ground_truth"]

        # list of (predicted, manual_assessment) pairs/tuples from all papers
        all_pairs.extend(paper_results["pairs"])

        year = paper_results["year"]

        # Collect per-field, per-category, and per-year pairs
        for detail in paper_results["details"]:
            if detail["status"] in ["correct", "incorrect"]:
                pair = (detail["predicted"], detail["ground_truth"])

                # Per-field
                field_pairs[detail["field"]].append(pair)

                # Per-category
                category = detail["category"]
                category_pairs[category].append(pair)

                # Per-year
                if year is not None:
                    year_pairs[year].append(pair)

        all_results[paper_title] = paper_results

    # Calculate overall accuracy
    total_compared = summary["total_correct"] + summary["total_incorrect"]
    summary["accuracy"] = summary["total_correct"] / total_compared if total_compared > 0 else 0

    return all_results, summary, all_pairs, field_pairs, category_pairs, year_pairs


def build_confusion_matrix(pairs):
    """Build confusion matrix from (predicted, manual_assessment) pairs."""
    labels = set()
    for pred, gt in pairs:
        labels.add(pred)
        labels.add(gt)
    labels = sorted(labels)

    # confusion_matrix[predicted][manual_assessment] = count
    confusion_matrix = defaultdict(lambda: defaultdict(int))
    for pred, gt in pairs:
        confusion_matrix[pred][gt] += 1

    return dict(confusion_matrix), labels


def calculate_all_metrics(pairs):
    """Calculate all metrics from pairs."""
    if not pairs:
        return None

    confusion_matrix, labels = build_confusion_matrix(pairs)

    # Cohen's Kappa
    kappa = calculate_cohens_kappa(confusion_matrix, labels)

    # Accuracy
    total = len(pairs)
    correct = sum(1 for pred, gt in pairs if pred == gt)
    accuracy = correct / total if total > 0 else 0

    return {
        "accuracy": accuracy,
        "cohens_kappa": kappa,
        "confusion_matrix": confusion_matrix,
        "labels": labels,
        "total_samples": total,
    }


def merge_n_na(pairs):
    """Merge N and NA into the same class (N)."""
    return [(pred if pred != "NA" else "N", gt if gt != "NA" else "N") for pred, gt in pairs]


def calculate_kappa_n_equals_na(pairs):
    """Calculate Cohen's kappa treating N and NA as the same class."""
    merged = merge_n_na(pairs)
    cm, labels = build_confusion_matrix(merged)
    return calculate_cohens_kappa(cm, labels)


def order_labels_yn_na(labels):
    """Order labels with Y, N, NA first, then others."""
    priority = ["Y", "N", "NA"]
    ordered = [l for l in priority if l in labels]
    ordered += [l for l in labels if l not in priority]
    return ordered


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def ensure_viz_dir():
    """Create visualization output directory if it doesn't exist."""
    Path(VIZ_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


def viz_confusion_matrix(metrics, filename="1_confusion_matrix.png"):
    """Generate confusion matrix heatmap."""
    if not metrics:
        return

    # Force Y, N, NA order
    all_labels = metrics["labels"]
    labels = order_labels_yn_na(all_labels)

    cm = metrics["confusion_matrix"]

    # Build matrix
    matrix = np.zeros((len(labels), len(labels)))
    for i, pred in enumerate(labels):
        for j, gt in enumerate(labels):
            matrix[i, j] = cm.get(pred, {}).get(gt, 0)

    # Create DataFrame for seaborn
    df_cm = pd.DataFrame(matrix, index=labels, columns=labels)

    fig = plt.figure(figsize=(3.5, 3))

    gs = gridspec.GridSpec(
        nrows=1,
        ncols=2,
        width_ratios=[1, 0.05],
        wspace=0.05
    )

    ax = fig.add_subplot(gs[0])
    ax_cbar = fig.add_subplot(gs[1])

    hm = sns.heatmap(
        df_cm,
        ax=ax,
        cmap=utils.sequential_cmap(),
        annot=True,
        fmt=".0f",
        annot_kws={"size": 10},
        linewidths=1,
        linecolor="black",
        cbar=False
    )
    utils.contrast_heatmap_text(ax)

    ax.set_xlabel("Human Assessment", fontsize=9)
    ax.set_ylabel("Predicted", fontsize=9)
    ax.set_title("Confusion Matrix", fontsize=10, fontweight='bold')
    ax.tick_params(labelsize=9)

    # Colorbar on right
    cbar = fig.colorbar(hm.collections[0], cax=ax_cbar, orientation="vertical")
    cbar.ax.tick_params(labelsize=8)

    plt.savefig(Path(VIZ_OUTPUT_DIR) / filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


def kappa_series(overall_metrics, overall_kappa_n_na, category_metrics, category_pairs):
    """Groups (overall + categories), their Kappa and their Kappa (N=NA)."""
    groups = ["Overall"]
    kappas = [overall_metrics["cohens_kappa"] if overall_metrics else 0]
    kappas_n_na = [overall_kappa_n_na]

    category_order = ["paper_meta", "methodology", "experimental_setup", "results", "artifacts"]
    category_short_names = {
        "paper_meta": "Paper Meta",
        "methodology": "Methodology",
        "experimental_setup": "Exp. Setup",
        "results": "Results",
        "artifacts": "Artifacts"
    }
    for cat in category_order:
        if cat in category_metrics:
            groups.append(category_short_names.get(cat, get_category_display_name(cat)))
            kappas.append(category_metrics[cat]["cohens_kappa"])
            pairs = category_pairs.get(cat, [])
            kappas_n_na.append(calculate_kappa_n_equals_na(pairs) if pairs else 0)
    return groups, kappas, kappas_n_na


def viz_kappa_comparison(overall_metrics, overall_kappa_n_na, category_metrics, category_pairs,
                         filename="3_kappa_comparison.png"):
    """Side-by-side comparison of Kappa vs Kappa (N=NA)."""
    groups, kappas, kappas_n_na = kappa_series(
        overall_metrics, overall_kappa_n_na, category_metrics, category_pairs
    )

    x = np.arange(len(groups))
    width = 0.35

    fig, ax = plt.subplots(figsize=(5.5, 2.5))

    bars1 = ax.bar(x - width / 2, kappas, width, label="Kappa", color=utils.PAIR_FIRST, edgecolor=utils.BAR_EDGE, linewidth=0.6)
    bars2 = ax.bar(x + width / 2, kappas_n_na, width, label="Kappa (N=NA)", color=utils.PAIR_SECOND, edgecolor=utils.BAR_EDGE, linewidth=0.6)

    ax.set_ylabel("Cohen's Kappa", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=45, ha="right", fontsize=8)
    ax.tick_params(axis='y', labelsize=8)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.22), ncol=2, fontsize=8)
    ax.set_ylim(0, 1)

    # Add value labels
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", fontsize=7)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", fontsize=7)

    ax.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)
    plt.tight_layout()
    plt.savefig(Path(VIZ_OUTPUT_DIR) / filename, dpi=150, bbox_inches="tight")
    plt.savefig((Path(VIZ_OUTPUT_DIR) / filename).with_suffix(".pdf"), bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


def viz_field_heatmap(field_metrics, filename="4_field_heatmap.png"):
    """Generate per-field accuracy and kappa heatmap."""
    if not field_metrics:
        return

    fields = list(field_metrics.keys())
    accuracies = [field_metrics[f]["accuracy"] for f in fields]
    kappas = [field_metrics[f]["cohens_kappa"] for f in fields]

    # Sort by accuracy (not kappa)
    sorted_idx = np.argsort(accuracies)[::-1]
    fields = [fields[i] for i in sorted_idx]
    accuracies = [accuracies[i] for i in sorted_idx]
    kappas = [kappas[i] for i in sorted_idx]

    # Create DataFrame for seaborn
    data = np.array([accuracies, kappas]).T
    df_heatmap = pd.DataFrame(data, index=fields, columns=["Accuracy", "Kappa"])

    # Set up compact figure with gridspec
    fig = plt.figure(figsize=(4.0, max(5, len(fields) * 0.18)))

    gs = gridspec.GridSpec(
        nrows=1,
        ncols=3,
        width_ratios=[0.45, 0.15, 0.02],
        wspace=0.05
    )

    ax_mid = fig.add_subplot(gs[0])    # field labels
    ax_right = fig.add_subplot(gs[1])  # heatmap
    ax_cbar = fig.add_subplot(gs[2])   # colorbar (far right)

    # Custom red-to-green colormap
    custom_cmap = utils.sequential_cmap()

    hm = sns.heatmap(
        df_heatmap,
        ax=ax_right,
        cmap=custom_cmap,
        vmin=0,
        vmax=1,
        linewidths=0.5,
        linecolor="white",
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        cbar=False
    )
    utils.contrast_heatmap_text(ax_right)

    ax_right.set_xlabel(None)
    ax_right.set_ylabel(None)
    ax_right.set_yticks([])
    ax_right.set_yticklabels([])
    ax_right.tick_params(left=False)
    ax_right.set_xticklabels(ax_right.get_xticklabels(), fontsize=8)

    # Colorbar on right
    cbar = fig.colorbar(hm.collections[0], cax=ax_cbar, orientation="vertical")
    cbar.set_label("Score", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    # Field labels in middle column
    ax_mid.axis("off")

    for i, field in enumerate(fields):
        label = get_field_display_name(field)
        ax_mid.text(
            1.0,
            i + 0.5,
            label,
            va="center",
            ha="right",
            fontsize=7
        )

    ax_mid.set_xlim(0, 1)
    ax_mid.set_ylim(len(fields), 0)

    plt.savefig(Path(VIZ_OUTPUT_DIR) / filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


def viz_class_distribution(all_pairs, filename="5_class_distribution.png"):
    """Generate class distribution bar chart."""
    if not all_pairs:
        return

    # Count ground truth and predicted distribution
    gt_counts = defaultdict(int)
    pred_counts = defaultdict(int)
    for pred, gt in all_pairs:
        gt_counts[gt] += 1
        pred_counts[pred] += 1

    # Order labels: Y, N, NA first, then others
    all_labels = set(gt_counts.keys()) | set(pred_counts.keys())
    priority_order = ["Y", "N", "NA", "Academic", "Mixed", "Industry", "Not stated", "Manual", "Automated"]
    labels = [l for l in priority_order if l in all_labels]
    labels += [l for l in all_labels if l not in labels]

    gt_vals = [gt_counts[l] for l in labels]
    pred_vals = [pred_counts[l] for l in labels]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(5.5, 2.5))

    ax.bar(x - width / 2, gt_vals, width, label="Human Assessment", color=utils.PAIR_FIRST, edgecolor=utils.BAR_EDGE, linewidth=0.6)
    ax.bar(x + width / 2, pred_vals, width, label="Predicted", color=utils.PAIR_SECOND, edgecolor=utils.BAR_EDGE, linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Count", fontsize=9)
    ax.tick_params(axis='y', labelsize=8)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.22), ncol=2, fontsize=8)

    ax.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)
    plt.tight_layout()
    plt.savefig(Path(VIZ_OUTPUT_DIR) / filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


def viz_error_pattern_heatmap(field_pairs, filename="6_error_pattern_heatmap.png"):
    """Generate error pattern heatmap showing confusion types per field (Y/N/NA fields only)."""
    if not field_pairs:
        return

    # Filter out non-Y/N/NA fields
    yn_na_field_pairs = {f: pairs for f, pairs in field_pairs.items() if f not in NON_YN_NA_FIELDS}

    if not yn_na_field_pairs:
        print("No Y/N/NA fields to display in error heatmap")
        return

    # Define error types (pred→gt)
    error_types = ["Y→N", "Y→NA", "N→Y", "N→NA", "NA→Y", "NA→N"]

    # Category order for grouping
    category_order = ["paper_meta", "methodology", "experimental_setup", "results", "artifacts"]

    # Group fields by category
    fields_by_category = defaultdict(list)
    for field in yn_na_field_pairs.keys():
        cat = CATEGORY_MAPPING.get(field, "unknown")
        fields_by_category[cat].append(field)

    # Build ordered field list and compute error counts
    ordered_fields = []
    field_errors = {}
    field_to_cat = {}

    for cat in category_order:
        cat_fields = fields_by_category.get(cat, [])
        cat_field_errors = []
        for field in cat_fields:
            pairs = yn_na_field_pairs[field]
            errors = {et: 0 for et in error_types}
            total_errors = 0
            for pred, gt in pairs:
                if pred != gt:
                    key = f"{pred}→{gt}"
                    if key in errors:
                        errors[key] += 1
                        total_errors += 1
            cat_field_errors.append((field, errors, total_errors))

        cat_field_errors.sort(key=lambda x: x[2], reverse=True)

        for field, errors, _ in cat_field_errors:
            ordered_fields.append(field)
            field_errors[field] = errors
            field_to_cat[field] = cat

    # Build matrix
    matrix = np.zeros((len(ordered_fields), len(error_types)))
    for i, field in enumerate(ordered_fields):
        for j, et in enumerate(error_types):
            matrix[i, j] = field_errors[field][et]

    # Create DataFrame for seaborn
    df_heatmap = pd.DataFrame(matrix, index=ordered_fields, columns=error_types)

    # Set up compact figure with gridspec
    fig = plt.figure(figsize=(4.4, max(5, len(ordered_fields) * 0.18)))

    gs = gridspec.GridSpec(
        nrows=1,
        ncols=3,
        width_ratios=[0.35, 0.25, 0.02],
        wspace=0.05
    )

    ax_mid = fig.add_subplot(gs[0])  # field labels
    ax_right = fig.add_subplot(gs[1])  # heatmap
    ax_cbar = fig.add_subplot(gs[2])  # colorbar (far right)

    # Heatmap
    # Pink ramp: error counts are a different quantity from the score heatmaps
    cmap = utils.sequential_cmap(utils.SEQUENTIAL_PINK)
    cmap.set_under('white')

    hm = sns.heatmap(
        df_heatmap,
        ax=ax_right,
        cmap=cmap,
        vmin=0.5,
        vmax=matrix.max() if matrix.max() > 0 else 1,
        linewidths=0.5,
        linecolor="white",
        annot=True,
        fmt=".0f",
        annot_kws={"size": 7},
        cbar=False
    )
    utils.contrast_heatmap_text(ax_right)

    ax_right.set_xlabel(None)
    ax_right.set_ylabel(None)
    ax_right.set_yticks([])
    ax_right.set_yticklabels([])
    ax_right.tick_params(left=False)
    ax_right.set_xticklabels(ax_right.get_xticklabels(), fontsize=8)

    # Colorbar
    cbar = fig.colorbar(
        hm.collections[0],
        cax=ax_cbar,
        orientation="vertical"
    )
    cbar.set_label("Error count", fontsize=8)
    ax_cbar.tick_params(labelsize=7)

    # Field labels in middle column
    ax_mid.axis("off")

    current_cat = None
    for i, field in enumerate(ordered_fields):
        cat = field_to_cat.get(field)
        label = get_field_display_name(field)

        # Add category header
        if cat != current_cat:
            current_cat = cat
            # Draw a subtle line above category groups (except first)
            if i > 0:
                ax_mid.axhline(y=i, color='gray', linewidth=0.5, linestyle='-')
                ax_right.axhline(y=i, color='black', linewidth=1)

        ax_mid.text(
            1.0,
            i + 0.5,
            label,
            va="center",
            ha="right",
            fontsize=7
        )

    ax_mid.set_xlim(0, 1)
    ax_mid.set_ylim(len(ordered_fields), 0)

    plt.savefig(Path(VIZ_OUTPUT_DIR) / filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


def viz_per_paper_accuracy_by_year(paper_accuracies, filename="7_per_paper_accuracy_by_year.png"):
    """Create box plot of per-paper accuracy grouped by year with yearly median line and individual points."""
    if not paper_accuracies:
        print("No data to plot")
        return

    # Group accuracies by year
    year_data = defaultdict(list)
    for paper_title, data in paper_accuracies.items():
        year = data.get("year")
        if year is not None:
            year_data[year].append(data["accuracy"])

    if not year_data:
        print("No year data available")
        return

    years = sorted(year_data.keys())
    medians = [np.median(year_data[y]) for y in years]
    means = [np.mean(year_data[y]) for y in years]

    # Build DataFrame for seaborn
    plot_data = []
    for year, accs in year_data.items():
        for acc in accs:
            plot_data.append({"year": year, "accuracy": acc})
    df = pd.DataFrame(plot_data)

    # Colors
    LIGHT_BLUE = utils.POINTS
    DARK_BLUE = utils.REFERENCE

    fig, ax = plt.subplots(figsize=(5.5, 2.1))

    # Strip plot (no jitter)
    sns.stripplot(
        data=df,
        x="year",
        y="accuracy",
        jitter=0,
        alpha=0.5,
        color=LIGHT_BLUE,
        size=6,
        zorder=1,
        ax=ax
    )

    # Box plot (transparent boxes with gray edges)
    sns.boxplot(
        data=df,
        x="year",
        y="accuracy",
        showcaps=True,
        boxprops={"facecolor": "none", "edgecolor": "gray", "linewidth": 1.5},
        whiskerprops={"color": "gray", "linewidth": 1.5},
        medianprops={"color": "gray", "linewidth": 1.5},
        capprops={"color": "gray", "linewidth": 1.5},
        showfliers=False,
        zorder=2,
        ax=ax
    )

    # Median line (dashed with circle markers)
    ax.plot(
        range(len(years)),
        medians,
        color=DARK_BLUE,
        marker="o",
        linestyle="--",
        linewidth=2,
        label="Yearly median",
        zorder=3
    )

    ax.plot(
        range(len(years)),
        means,
        color=utils.ACCENT,  # to distinguish from median
        marker="s",
        linestyle=":",
        linewidth=2,
        markersize=5,
        label="Yearly mean",
        zorder=3
    )

    ax.set_ylim(0.3, 1.05)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.1f}"))

    ax.set_xlabel("")
    ax.set_ylabel("Accuracy")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=2)

    ax.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)
    fig.tight_layout()
    plt.savefig(Path(VIZ_OUTPUT_DIR) / filename, dpi=150, bbox_inches="tight")
    plt.savefig((Path(VIZ_OUTPUT_DIR) / filename).with_suffix(".pdf"), bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


# Side-by-side figures for the paper: one panel per model, full text width.
PAPER_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 9,
    "text.color": utils.TEXT,
    "axes.labelcolor": utils.TEXT,
    "xtick.color": utils.TEXT,
    "ytick.color": utils.TEXT,
    "axes.edgecolor": utils.FRAME,
    "axes.linewidth": 0.8,
}
PAPER_WIDTH = 5.4  # inches, text width of the single-column ACM layout (acmsmall)


def style_panels(fig, axes, models, handles, labels):
    """Titles, one legend centered below the panels, margins cropped to the content."""
    for ax, model in zip(axes, models):
        ax.set_title(utils.RECAP_MODEL_NAMES[model], pad=3)
        ax.set_xlabel("")
        ax.yaxis.grid(True, color=utils.GRID, linewidth=0.6, zorder=0)
        ax.xaxis.grid(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=2, pad=2)
    axes[1].tick_params(axis="y", left=False)
    legend = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0),
                        ncol=2, frameon=False, borderaxespad=0, borderpad=0)
    fig.canvas.draw()
    bottom = (legend.get_window_extent().height + 4 * fig.dpi / 72) / fig.bbox.height  # 4 pt gap
    fig.tight_layout(rect=(0, bottom, 1, 1), pad=0, w_pad=0.7)
    center = (axes[0].get_position().x0 + axes[1].get_position().x1) / 2
    legend.set_bbox_to_anchor((center, 0))


def viz_accuracy_by_year_side_by_side(results, figures_dir, name="recap-accuracy-per-year"):
    """Per-paper accuracy by year, one panel per model."""
    box_width = 0.8
    line_kw = {"linewidth": 1.3, "markersize": 3.5, "zorder": 3}
    gray = {"color": "gray", "linewidth": 1.0}
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(PAPER_WIDTH, 1.4), sharey=True)
        np.random.seed(0)  # seaborn draws the jitter with np.random: same figure at every run
        for ax, (model, result) in zip(axes, results.items()):
            df = pd.DataFrame(
                {"year": int(d["year"]), "accuracy": d["accuracy"]}
                for d in result["paper_accuracies"].values() if d.get("year") is not None
            )
            yearly = df.groupby("year")["accuracy"].agg(["median", "mean"]).sort_index()
            sns.stripplot(data=df, x="year", y="accuracy", jitter=box_width / 2 * 0.7, alpha=0.5,
                          color=utils.POINTS, size=3, zorder=1, ax=ax)
            sns.boxplot(data=df, x="year", y="accuracy", width=box_width, showcaps=True, showfliers=False,
                        boxprops={"facecolor": "none", "edgecolor": "gray", "linewidth": 1.0},
                        whiskerprops=gray, medianprops=gray, capprops=gray, zorder=2, ax=ax)
            xs = range(len(yearly))
            ax.plot(xs, yearly["median"], color=utils.REFERENCE, marker="o", linestyle="--",
                    label="Yearly median", **line_kw)
            ax.plot(xs, yearly["mean"], color=utils.ACCENT, marker="s", linestyle=":",
                    label="Yearly mean", **line_kw)
            ax.set_ylabel("")
            ax.set_ylim(0.25, 1.05)
            ax.yaxis.set_major_locator(MultipleLocator(0.2))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:.1f}"))
            ax.set_xlim(-0.6, len(yearly) - 0.4)
            ax.set_xticks(list(xs))  # four-digit years overlap when horizontal at this width
            ax.set_xticklabels([f"\u2019{year % 100:02d}" for year in yearly.index])
        axes[0].set_ylabel("Accuracy")
        style_panels(fig, axes, list(results), *axes[0].get_legend_handles_labels())
        utils.save_figure(fig, name, folder=figures_dir, pad=0.01)
    plt.close(fig)
    print(f"Saved: {figures_dir}/{name}.pdf")


def viz_kappa_side_by_side(results, figures_dir, name="recap-kappa"):
    """Kappa and Kappa (N=NA), overall and per category, one panel per model."""
    width = 0.38
    two_lines = {"Paper Meta": "Paper\nMeta", "Methodology": "Method-\nology", "Exp. Setup": "Exp.\nSetup"}
    bar_kw = {"edgecolor": utils.BAR_EDGE, "linewidth": 0.6, "zorder": 2}
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(PAPER_WIDTH, 1.5), sharey=True)
        for ax, (model, result) in zip(axes, results.items()):
            metrics = result["metrics"]
            groups, kappas, kappas_n_na = kappa_series(
                metrics["overall"], metrics["kappa_n_na"], metrics["category"], result["category_pairs"]
            )
            x = np.arange(len(groups))
            for offset, values, label, color in (
                (-width / 2, kappas, "Kappa", utils.PAIR_FIRST),
                (width / 2, kappas_n_na, "Kappa (N=NA)", utils.PAIR_SECOND),
            ):
                bars = ax.bar(x + offset, values, width, label=label, color=color, **bar_kw)
                for bar in bars:  # vertical: two horizontal values per group do not fit
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center",
                            va="bottom", rotation=90, fontsize=7, zorder=3)
            ax.set_xticks(x)
            ax.set_xticklabels([two_lines.get(group, group) for group in groups], fontsize=7.5)
            ax.set_xlim(-0.5, len(groups) - 0.5)
            ax.set_ylim(0, 1.35)
            ax.set_yticks(np.arange(0, 1.01, 0.2))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:.1f}"))
        axes[0].set_ylabel("Cohen's Kappa")
        style_panels(fig, axes, list(results), *axes[0].get_legend_handles_labels())
        utils.save_figure(fig, name, folder=figures_dir, pad=0.01)
    plt.close(fig)
    print(f"Saved: {figures_dir}/{name}.pdf")


def viz_error_patterns_side_by_side(results, figures_dir, name="recap-error-patterns"):
    """Error patterns (predicted -> human) of the Y/N/NA fields, one panel per model, same rows in both."""
    errors = ["Y→N", "Y→NA", "N→Y", "N→NA", "NA→Y", "NA→N"]
    categories = [("paper_meta", "Paper Meta"), ("methodology", "Methodology"),
                  ("experimental_setup", "Exp. Setup"), ("results", "Results"), ("artifacts", "Artifacts")]
    models = list(results)
    counts = {}
    for model, result in results.items():
        counts[model] = {}
        for field, pairs in result["field_pairs"].items():
            if field in NON_YN_NA_FIELDS:
                continue
            c = dict.fromkeys(errors, 0)
            for pred, gt in pairs:
                if pred != gt and f"{pred}→{gt}" in c:
                    c[f"{pred}→{gt}"] += 1
            counts[model][field] = c
    fields = sorted(set().union(*(counts[m] for m in models)))
    zero = dict.fromkeys(errors, 0)

    # Rows: a thin header band per category, then its fields by the errors of both models together
    head = 0.55
    rows, centres, headers, y = [], [], [], 0.0
    for cat, label in categories:
        cat_fields = [f for f in fields if CATEGORY_MAPPING.get(f) == cat]
        cat_fields.sort(key=lambda f: -sum(sum(counts[m].get(f, zero).values()) for m in models))
        headers.append((label, y + head / 2))
        y += head
        for f in cat_fields:
            rows.append(f)
            centres.append(y + 0.5)
            y += 1
    n_units = y
    vmax = max(counts[m].get(f, zero)[e] for m in models for f in rows for e in errors)
    cmap = utils.sequential_cmap(utils.SEQUENTIAL_PINK)  # error counts: not the blue score ramp
    norm = matplotlib.colors.Normalize(0.5, vmax)

    width, label_w, gap, cbar_w = PAPER_WIDTH, 1.45, 0.1, 0.09
    row_h, top, bottom = 0.105, 0.17, 0.36
    height = n_units * row_h + top + bottom
    panel_w = (width - label_w - gap - 0.08 - cbar_w - 0.36) / 2
    rc = {**PAPER_RC, "font.size": 7, "xtick.labelsize": 6.5}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(width, height))
        axes, x = [], label_w
        for model in models:
            ax = fig.add_axes([x / width, bottom / height, panel_w / width, n_units * row_h / height])
            axes.append(ax)
            for yc, f in zip(centres, rows):
                for j, e in enumerate(errors):
                    v = counts[model].get(f, zero)[e]
                    fill = "#FFFFFF" if v < 1 else matplotlib.colors.to_hex(cmap(norm(v))).upper()
                    ax.add_patch(plt.Rectangle((j, yc - 0.5), 1, 1, facecolor=fill, edgecolor="white", linewidth=0.5))
                    ax.text(j + 0.5, yc, f"{v}", ha="center", va="center", fontsize=6, color=utils.text_on(fill))
            for _, yh in headers[1:]:
                ax.axhline(yh, color=utils.FRAME, linewidth=0.7)
            ax.set_xlim(0, len(errors))
            ax.set_ylim(n_units, 0)
            ax.set_xticks(np.arange(len(errors)) + 0.5)
            ax.set_xticklabels(errors, rotation=90)
            ax.set_yticks([])
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(utils.RECAP_MODEL_NAMES[model], fontsize=7.5, pad=2)
            x += panel_w + gap
        for yc, f in zip(centres, rows):
            axes[0].annotate(get_field_display_name(f), (0, yc), xycoords=("axes fraction", "data"),
                             xytext=(-3, 0), textcoords="offset points", ha="right", va="center",
                             fontsize=6.5, annotation_clip=False)
        for label, yh in headers:
            axes[0].annotate(label, (0, yh), xycoords=("axes fraction", "data"), xytext=(-label_w * 72 + 1, 0),
                             textcoords="offset points", ha="left", va="center", fontsize=6.5,
                             fontweight="bold", annotation_clip=False)
        cax = fig.add_axes([(x - gap + 0.08) / width, bottom / height, cbar_w / width, n_units * row_h / height])
        cbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), cax=cax)
        cbar.set_label("Error count (predicted → human)", fontsize=6.5)
        cbar.outline.set_linewidth(0.5)
        cax.tick_params(labelsize=6, length=2)
        utils.save_figure(fig, name, folder=figures_dir, pad=0.01)
    plt.close(fig)
    print(f"Saved: {figures_dir}/{name}.pdf")


def calculate_all_breakdowns(all_pairs, field_pairs, category_pairs, year_pairs):
    """Calculate metrics for all breakdowns."""
    # overall metrics
    overall = calculate_all_metrics(all_pairs)
    # kappa when N=NA
    kappa_n_na = calculate_kappa_n_equals_na(all_pairs)

    # per field metrics
    field_metrics = {}
    for field, pairs in field_pairs.items():
        if pairs:
            field_metrics[field] = calculate_all_metrics(pairs)

    # per category metrics
    category_metrics = {}
    for cat, pairs in category_pairs.items():
        if pairs:
            category_metrics[cat] = calculate_all_metrics(pairs)

    # per year metrics
    year_metrics = {}
    for year, pairs in year_pairs.items():
        if pairs:
            year_metrics[year] = calculate_all_metrics(pairs)

    return {
        "overall": overall,
        "kappa_n_na": kappa_n_na,
        "field": field_metrics,
        "category": category_metrics,
        "year": year_metrics,
    }


def print_report(summary, metrics, paper_accuracies):
    """Print a clean, consolidated evaluation report."""

    # Header
    print("\n" + "=" * 70)
    print("EVALUATION REPORT")
    print("=" * 70)

    # Overall summary
    print(f"""
Papers: {summary['papers_found']}/{summary['total_papers']} found in manual assessment
Predictions: {summary['total_correct']} correct, {summary['total_incorrect']} incorrect
Missing: {summary['total_missing_prediction']} predictions, {summary['total_missing_ground_truth']} manual assessment

OVERALL ACCURACY: {summary['accuracy']:.1%}
COHEN'S KAPPA:    {metrics['overall']['cohens_kappa']:.3f}
KAPPA (N=NA):     {metrics['kappa_n_na']:.3f}
""")

    # Per-paper stats
    accs = [p["accuracy"] for p in paper_accuracies.values()]
    print(
        f"Per-paper: mean={np.mean(accs):.1%}, median={np.median(accs):.1%}, std={np.std(accs):.1%}, min={np.min(accs):.1%}, max={np.max(accs):.1%}")

    # Category breakdown
    print("\n" + "-" * 70)
    print("BY CATEGORY")
    print("-" * 70)
    print(f"{'Category':<25} {'Accuracy':>10} {'Kappa':>10} {'N':>8}")
    for cat in ["paper_meta", "methodology", "experimental_setup", "results", "artifacts"]:
        if cat in metrics["category"]:
            m = metrics["category"][cat]
            print(
                f"{get_category_display_name(cat):<25} {m['accuracy']:>9.1%} {m['cohens_kappa']:>10.3f} {m['total_samples']:>8}")

    # Year breakdown
    if metrics["year"]:
        print("\n" + "-" * 70)
        print("BY YEAR")
        print("-" * 70)
        print(f"{'Year':<10} {'Accuracy':>10} {'Kappa':>10} {'N':>8}")
        for year in sorted(metrics["year"].keys()):
            m = metrics["year"][year]
            print(f"{year:<10} {m['accuracy']:>9.1%} {m['cohens_kappa']:>10.3f} {m['total_samples']:>8}")

    # Field breakdown (sorted by kappa)
    print("\n" + "-" * 70)
    print("BY FIELD (sorted by kappa)")
    print("-" * 70)
    print(f"{'Field':<40} {'Accuracy':>10} {'Kappa':>10} {'N':>8}")
    sorted_fields = sorted(metrics["field"].items(), key=lambda x: x[1]["cohens_kappa"])
    for field, m in sorted_fields:
        print(
            f"{get_field_display_name(field):<40} {m['accuracy']:>9.1%} {m['cohens_kappa']:>10.3f} {m['total_samples']:>8}")

    # Confusion matrix
    print("\n" + "-" * 70)
    print("CONFUSION MATRIX (rows=predicted, cols=manual_assessment)")
    print("-" * 70)
    labels = order_labels_yn_na(metrics["overall"]["labels"])
    cm = metrics["overall"]["confusion_matrix"]

    header = f"{'':>12}" + "".join(f"{l:>8}" for l in labels)
    print(header)
    for pred in labels:
        row = f"{pred:>12}"
        for gt in labels:
            row += f"{cm.get(pred, {}).get(gt, 0):>8}"
        print(row)

    print("\n" + "=" * 70)


@click.command()
@click.option(
    "--model", "models",
    type=click.Choice(["all", *utils.RECAP_RUNS]),
    default="all",
    show_default=True,
    help="RECAP model to score.",
)
@click.option(
    "--max-year",
    type=int,
    default=None,
    help="Score only the papers published up to this year (default: all).",
)
@click.option(
    "--output-dir",
    default="results",
    show_default=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Results go to <output-dir>/<model>/.",
)
@click.option(
    "--original-checklists",
    is_flag=True,
    help="GECCO paper setup: the checklists as they were before the rerun (changes.csv), "
         "and artifacts_provided scored too.",
)
def main(models, max_year, output_dir, original_checklists):
    """Score the RECAP checklists against the human assessment."""
    results = {}
    for model in (utils.RECAP_RUNS if models == "all" else [models]):
        click.echo(f"\n=== {model} ===")
        results[model] = score_model(model, max_year, output_dir / model, corrected=not original_checklists)

    # The paper figures need both models, on all the years, with the corrected checklists
    if models == "all" and max_year is None and not original_checklists:
        viz_accuracy_by_year_side_by_side(results, "results/figures")
        viz_kappa_side_by_side(results, "results/figures")
        viz_error_patterns_side_by_side(results, "results/figures")


def score_model(model, max_year, out_dir, corrected=True):
    global VIZ_OUTPUT_DIR
    VIZ_OUTPUT_DIR = out_dir / "evaluation"

    # Papers with a partial checklist are left out, as in the GECCO paper.
    skipped_papers = utils.load_recap_skipped(model, corrected)

    # Load manual assessment (excluding "Excluded" papers and skipped papers)
    df = utils.load_human_with_sheet_headers(max_year)
    ground_truth = {}
    excluded_csv = 0
    for _, row in df.iterrows():
        title = row.get("Title")
        if pd.isna(title) or title == "":
            continue
        status = str(row.get("Included/Excluded", "")).strip().lower()
        if status == "excluded":
            excluded_csv += 1
            skipped_papers.add(title)  # Add to skipped so predictions also excluded
            continue
        if title in skipped_papers:
            continue
        ground_truth[title] = row

    # Load predictions (excluding skipped papers). Papers without a human
    # assessment (TELO, or later than --max-year) cannot be scored.
    checklists, no_human = utils.load_recap_checklists(model, df["Title"], corrected)
    predictions = {t: c for t, c in checklists.items() if t not in skipped_papers}

    print(f"Excluded {excluded_csv} papers marked 'Excluded' in CSV")
    print(f"Excluded {len(skipped_papers)} total skipped papers")
    print(f"Ignored {len(no_human)} checklists without a human assessment")
    print(f"Loaded {len(predictions)} predictions, {len(ground_truth)} manual assessment papers")
    included = set(ground_truth) | (skipped_papers & set(df.loc[df["Included/Excluded"].str.strip().str.lower()
                                                                != "excluded", "Title"]))
    partial = included & skipped_papers & set(checklists)
    print(f"Included papers: {len(included)}; scored: {len(set(predictions) & set(ground_truth))}; "
          f"not scored: {len(partial)} with a partial checklist, {len(included - set(checklists))} without a checklist")
    if corrected:
        for title in sorted(partial - utils.load_recap_skipped(model, corrected=False)):
            print(f"  partial since the rerun: {title}")

    # Evaluate
    # The GECCO setup (original checklists) also scores GECCO_ONLY_FIELDS
    all_results, summary, all_pairs, field_pairs, category_pairs, year_pairs = evaluate_all(
        predictions, ground_truth, gecco_fields=not corrected)

    # Calculate overall metrics, per field, per category and per year metrics
    metrics = calculate_all_breakdowns(all_pairs, field_pairs, category_pairs, year_pairs)

    # Calculate per-paper accuracy
    paper_accuracies = calculate_per_paper_accuracy(all_results)

    # Print report
    print_report(summary, metrics, paper_accuracies)

    # Generate visualizations
    ensure_viz_dir()
    print("Generating visualizations...")
    viz_confusion_matrix(metrics["overall"])
    viz_kappa_comparison(metrics["overall"], metrics["kappa_n_na"], metrics["category"], category_pairs)
    viz_field_heatmap(metrics["field"])
    viz_class_distribution(all_pairs)
    viz_error_pattern_heatmap(field_pairs)
    viz_per_paper_accuracy_by_year(paper_accuracies)
    print(f"Saved visualizations to: {VIZ_OUTPUT_DIR}")

    # Save JSON results
    output_path = out_dir / "evaluation_results.json"
    serializable_results = {
        "summary": summary,
        "metrics": metrics,
        "paper_accuracies": paper_accuracies,
        "paper_details": all_results,
    }
    with open(output_path, "w") as f:
        json.dump(serializable_results, f, indent=2, default=str)
    print(f"Saved results to: {output_path}")
    return {"metrics": metrics, "category_pairs": category_pairs, "field_pairs": field_pairs,
            "paper_accuracies": paper_accuracies}


if __name__ == "__main__":
    main()
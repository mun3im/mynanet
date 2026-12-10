#!/usr/bin/env python3
"""
Compare results from 1p, 1j, 1o model runs.

Parses results_summary.txt from each model/seed combination and produces:
  1. Summary table (CSV + markdown)
  2. Per-model accuracy averages and std dev
  3. Size vs accuracy tradeoff analysis
  4. Recommendation

Usage:
  python compare_variants_1p_1j_1o.py                    # scan current dir
  python compare_variants_1p_1j_1o.py results_mygardenbird_1_linux/

Output:
  - variants_comparison_summary.csv
  - variants_comparison_summary.md
  - variants_comparison_analysis.txt
"""

import os
import sys
import re
from collections import defaultdict
from pathlib import Path

def parse_summary(summary_file):
    """Parse results_summary.txt for key metrics."""
    if not os.path.exists(summary_file):
        return None

    result = {}
    try:
        with open(summary_file, 'r') as f:
            content = f.read()

        # Extract FP32 accuracy
        fp32_match = re.search(r'FP32:\s+([\d.]+)%', content)
        result['fp32_acc'] = float(fp32_match.group(1)) if fp32_match else None

        # Extract INT8 accuracy
        int8_match = re.search(r'INT8:\s+([\d.]+)%', content)
        result['int8_acc'] = float(int8_match.group(1)) if int8_match else None

        # Extract drop
        drop_match = re.search(r'Drop:\s+([-+][\d.]+)%', content)
        result['drop'] = float(drop_match.group(1)) if drop_match else None

        # Extract total params
        params_match = re.search(r'Total params:\s+([\d,]+)', content)
        if params_match:
            result['params'] = int(params_match.group(1).replace(',', ''))

        # Extract INT8 size
        size_match = re.search(r'(\d+\.?\d*)\s*KB', content)
        if size_match:
            result['int8_size_kb'] = float(size_match.group(1))

    except Exception as e:
        print(f"Error parsing {summary_file}: {e}", file=sys.stderr)
        return None

    return result if result.get('int8_acc') is not None else None


def collect_results(base_dir):
    """Collect results from all model directories."""
    results = defaultdict(lambda: defaultdict(list))

    # Find all model directories matching 1p/1j/1o pattern
    for entry in os.listdir(base_dir):
        full_path = os.path.join(base_dir, entry)
        if not os.path.isdir(full_path):
            continue

        # Extract model ID (1p, 1j, 1o) and seed from directory name
        match = re.search(r'(1[pjo])_.*_rand(\d+)_', entry)
        if not match:
            continue

        model_id = match.group(1)
        seed = int(match.group(2))

        summary_file = os.path.join(full_path, 'results_summary.txt')
        data = parse_summary(summary_file)

        if data:
            results[model_id][seed] = data

    return results


def compute_stats(results):
    """Compute mean and std dev per model."""
    stats = {}

    for model_id in sorted(results.keys()):
        seeds_data = results[model_id]
        seeds = sorted(seeds_data.keys())

        if not seeds:
            continue

        int8_accs = [seeds_data[s]['int8_acc'] for s in seeds if seeds_data[s]['int8_acc'] is not None]
        fp32_accs = [seeds_data[s]['fp32_acc'] for s in seeds if seeds_data[s]['fp32_acc'] is not None]
        drops = [seeds_data[s]['drop'] for s in seeds if seeds_data[s]['drop'] is not None]
        params = seeds_data[seeds[0]].get('params')
        sizes = [seeds_data[s].get('int8_size_kb') for s in seeds if seeds_data[s].get('int8_size_kb')]

        import statistics

        stats[model_id] = {
            'seeds': seeds,
            'int8_acc_mean': statistics.mean(int8_accs) if int8_accs else None,
            'int8_acc_stdev': statistics.stdev(int8_accs) if len(int8_accs) > 1 else 0.0,
            'fp32_acc_mean': statistics.mean(fp32_accs) if fp32_accs else None,
            'drop_mean': statistics.mean(drops) if drops else None,
            'params': params,
            'int8_size_kb': sizes[0] if sizes else None,  # Should be same across seeds
        }

    return stats


def format_csv(stats):
    """Format results as CSV."""
    lines = [
        "Model,Seeds,Params,INT8 Size (KB),FP32 Mean,INT8 Mean ± SD,Drop (pp),Deployment"
    ]

    model_order = ['1j', '1o', '1p']
    for model_id in model_order:
        if model_id not in stats:
            continue

        s = stats[model_id]
        seeds_str = "/".join(str(seed) for seed in s['seeds'])
        params = f"{s['params']:,}" if s['params'] else "—"
        size = f"{s['int8_size_kb']:.1f}" if s['int8_size_kb'] else "—"
        fp32 = f"{s['fp32_acc_mean']:.2f}%" if s['fp32_acc_mean'] else "—"
        int8 = f"{s['int8_acc_mean']:.2f} ± {s['int8_acc_stdev']:.2f}%" if s['int8_acc_mean'] else "—"
        drop = f"{s['drop_mean']:+.2f}" if s['drop_mean'] else "—"

        # Deployment assessment
        size_ok = s['int8_size_kb'] < 512 if s['int8_size_kb'] else None
        acc_ok = s['int8_acc_mean'] >= 90 if s['int8_acc_mean'] else None
        deployment = "✓" if (size_ok and acc_ok) else ("⚠" if size_ok or acc_ok else "✗")

        lines.append(f"{model_id},{seeds_str},{params},{size},{fp32},{int8},{drop},{deployment}")

    return "\n".join(lines)


def format_markdown(stats):
    """Format results as Markdown table."""
    lines = [
        "| Model | Seeds | Params | INT8 KB | FP32 Mean | INT8 Mean ± SD | Drop (pp) | MCU |",
        "|-------|-------|--------|---------|-----------|----------------|-----------|-----|",
    ]

    model_order = ['1j', '1o', '1p']
    for model_id in model_order:
        if model_id not in stats:
            continue

        s = stats[model_id]
        seeds_str = "/".join(str(seed) for seed in s['seeds'])
        params = f"{s['params']:,}" if s['params'] else "—"
        size = f"{s['int8_size_kb']:.1f}" if s['int8_size_kb'] else "—"
        fp32 = f"{s['fp32_acc_mean']:.2f}%" if s['fp32_acc_mean'] else "—"
        int8 = f"{s['int8_acc_mean']:.2f} ± {s['int8_acc_stdev']:.2f}%" if s['int8_acc_mean'] else "—"
        drop = f"{s['drop_mean']:+.2f}" if s['drop_mean'] else "—"

        # MCU compatibility
        size_ok = s['int8_size_kb'] < 512 if s['int8_size_kb'] else None
        acc_ok = s['int8_acc_mean'] >= 90 if s['int8_acc_mean'] else None
        mcu = "✓" if (size_ok and acc_ok) else ("⚠" if size_ok or acc_ok else "✗")

        lines.append(f"| **{model_id}** | {seeds_str} | {params} | {size} | {fp32} | {int8} | {drop} | {mcu} |")

    return "\n".join(lines)


def format_analysis(stats):
    """Generate analysis and recommendations."""
    lines = [
        "╔════════════════════════════════════════════════════════════════╗",
        "║  Model Comparison Analysis — 1p (WrenNet) vs 1j (Baseline) vs 1o (Compact)  ║",
        "╚════════════════════════════════════════════════════════════════╝",
        "",
    ]

    if not stats:
        lines.append("No results found.")
        return "\n".join(lines)

    model_order = ['1j', '1o', '1p']
    available = [m for m in model_order if m in stats]

    # Key metrics per model
    lines.append("SUMMARY BY MODEL")
    lines.append("=" * 70)
    for model_id in available:
        s = stats[model_id]
        lines.append(f"\n{model_id}:")
        lines.append(f"  Seeds:         {'/'.join(str(seed) for seed in s['seeds'])}")
        lines.append(f"  Params:        {s['params']:,}" if s['params'] else "  Params:        —")
        lines.append(f"  INT8 Size:     {s['int8_size_kb']:.1f} KB" if s['int8_size_kb'] else "  INT8 Size:     —")
        lines.append(f"  FP32 Acc:      {s['fp32_acc_mean']:.2f}%" if s['fp32_acc_mean'] else "  FP32 Acc:      —")
        lines.append(f"  INT8 Acc:      {s['int8_acc_mean']:.2f} ± {s['int8_acc_stdev']:.2f}%" if s['int8_acc_mean'] else "  INT8 Acc:      —")
        lines.append(f"  Q-Drop:        {s['drop_mean']:+.2f} pp" if s['drop_mean'] else "  Q-Drop:        —")

        # Assessment
        size_ok = s['int8_size_kb'] < 512 if s['int8_size_kb'] else None
        acc_ok = s['int8_acc_mean'] >= 90 if s['int8_acc_mean'] else None
        if size_ok and acc_ok:
            lines.append(f"  Status:        ✓ H7-DEPLOYABLE")
        elif size_ok:
            lines.append(f"  Status:        ⚠ Size OK, accuracy below 90%")
        elif acc_ok:
            lines.append(f"  Status:        ⚠ Accuracy OK, size > 512 KB")
        else:
            lines.append(f"  Status:        ✗ Not H7-deployable")

    # Comparisons
    if len(available) >= 2:
        lines.append("\n" + "=" * 70)
        lines.append("COMPARISONS")
        lines.append("=" * 70)

        if '1j' in stats and '1o' in stats:
            acc_diff = stats['1j']['int8_acc_mean'] - stats['1o']['int8_acc_mean']
            size_diff = stats['1o']['int8_size_kb'] - stats['1j']['int8_size_kb']
            lines.append(f"\n1j vs 1o:")
            lines.append(f"  Accuracy delta:  {acc_diff:+.2f} pp (1j {'better' if acc_diff > 0 else 'worse'})")
            lines.append(f"  Size delta:      {size_diff:+.1f} KB (1o {'-' + str(abs(int(size_diff))) + ' KB smaller' if size_diff < 0 else 'larger'})")

        if '1j' in stats and '1p' in stats:
            acc_diff = stats['1j']['int8_acc_mean'] - stats['1p']['int8_acc_mean']
            size_diff = stats['1p']['int8_size_kb'] - stats['1j']['int8_size_kb']
            lines.append(f"\n1j vs 1p:")
            lines.append(f"  Accuracy delta:  {acc_diff:+.2f} pp (1j {'better' if acc_diff > 0 else 'better'} / 1p {'advantage' if acc_diff < 0 else 'weaker'})")
            lines.append(f"  Size delta:      {size_diff:+.1f} KB (1p {'-' + str(abs(int(size_diff))) + ' KB smaller' if size_diff < 0 else 'larger'})")
            lines.append(f"  Adaptive freq:   {'✓ Learnable warping may adapt to bird vocalizations' if acc_diff >= -1 else '✗ Fixed mel-scale better for this task'}")

        if '1o' in stats and '1p' in stats:
            acc_diff = stats['1p']['int8_acc_mean'] - stats['1o']['int8_acc_mean']
            size_diff = stats['1p']['int8_size_kb'] - stats['1o']['int8_size_kb']
            lines.append(f"\n1o vs 1p:")
            lines.append(f"  Accuracy delta:  {acc_diff:+.2f} pp (1p {'better' if acc_diff > 0 else 'weaker'})")
            lines.append(f"  Size delta:      {size_diff:+.1f} KB (1p {'-' + str(abs(int(size_diff))) + ' KB smaller' if size_diff < 0 else 'larger'})")

    # Recommendations
    lines.append("\n" + "=" * 70)
    lines.append("RECOMMENDATIONS")
    lines.append("=" * 70)

    if '1j' in stats:
        s = stats['1j']
        if s['int8_acc_mean'] >= 94.5 and s['int8_size_kb'] < 280:
            lines.append(f"\n1j (MBV3-SE):    ✓ PRIMARY CHOICE")
            lines.append(f"  • Best accuracy ({s['int8_acc_mean']:.2f}%)")
            lines.append(f"  • Proven performance (3 seeds)")
            lines.append(f"  • Well-understood architecture")

    if '1o' in stats:
        s = stats['1o']
        if s['int8_size_kb'] < 200 and s['int8_acc_mean'] >= 93:
            lines.append(f"\n1o (MatchboxNet): ✓ ALTERNATIVE FOR SIZE")
            lines.append(f"  • Most compact ({s['int8_size_kb']:.1f} KB, −{(stats['1j']['int8_size_kb'] - s['int8_size_kb']):.0f}% vs 1j)")
            lines.append(f"  • Solid accuracy ({s['int8_acc_mean']:.2f}%)")
            lines.append(f"  • Use if flash/RAM is critical")

    if '1p' in stats:
        s = stats['1p']
        if '1j' in stats:
            j_acc = stats['1j']['int8_acc_mean']
            delta = s['int8_acc_mean'] - j_acc
            if delta >= -0.5:
                lines.append(f"\n1p (WrenNet):    ✓ RESEARCH DIRECTION")
                lines.append(f"  • Learnable frequency warping ({delta:+.2f} pp vs 1j)")
                lines.append(f"  • Adaptive mel-scale replacement")
                if delta >= 0:
                    lines.append(f"  • Advantage: frequency adaptation may benefit cross-dataset generalization")
                else:
                    lines.append(f"  • Note: marginal cost for minimal gain; consider if dataset grows")
            else:
                lines.append(f"\n1p (WrenNet):    ⚠ LIMITED BENEFIT")
                lines.append(f"  • Learnable frequency warping underperforms ({delta:.2f} pp below 1j)")
                lines.append(f"  • Fixed mel-scale sufficient for this task")

    lines.append("\n" + "=" * 70)
    return "\n".join(lines)


def main():
    if len(sys.argv) > 1:
        base_dir = sys.argv[1]
    else:
        base_dir = "."

    base_dir = os.path.abspath(base_dir)

    if not os.path.isdir(base_dir):
        print(f"Error: {base_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    print(f"Scanning {base_dir} for results...")
    results = collect_results(base_dir)

    if not results:
        print("No results found.", file=sys.stderr)
        sys.exit(1)

    print(f"Found {sum(len(v) for v in results.values())} runs across {len(results)} models\n")

    # Compute statistics
    stats = compute_stats(results)

    # Generate outputs
    csv_text = format_csv(stats)
    md_text = format_markdown(stats)
    analysis_text = format_analysis(stats)

    # Print to console
    print("\n" + "=" * 70)
    print("COMPARISON TABLE (CSV)")
    print("=" * 70)
    print(csv_text)

    print("\n" + "=" * 70)
    print("COMPARISON TABLE (MARKDOWN)")
    print("=" * 70)
    print(md_text)

    print("\n" + analysis_text)

    # Save to files
    output_dir = base_dir
    csv_file = os.path.join(output_dir, 'variants_comparison_summary.csv')
    md_file = os.path.join(output_dir, 'variants_comparison_summary.md')
    analysis_file = os.path.join(output_dir, 'variants_comparison_analysis.txt')

    with open(csv_file, 'w') as f:
        f.write(csv_text)
    print(f"\n✓ Saved: {csv_file}")

    with open(md_file, 'w') as f:
        f.write(md_text)
    print(f"✓ Saved: {md_file}")

    with open(analysis_file, 'w') as f:
        f.write(analysis_text)
    print(f"✓ Saved: {analysis_file}")


if __name__ == '__main__':
    main()

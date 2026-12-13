"""把一个或多个 benchmark CSV 画成汇报用的图，并导出画图用的数据表。

  python plot_results.py results/5070ti_causal.csv results/4060_causal.csv --out figures/
  python plot_results.py results/5070ti_*.csv --out figures/5070ti --no-figures   # 只导出数据

按 (suite, 设备, dtype, heads, kv_heads, head_dim, index_dim) 分组，不同形状的结果不会混在一张图里。
每组输出三张图：
  latency_*.png   单层延迟随长度变化（对数坐标），实线为硬件 kernel，虚线为 PyTorch 参考。
  speedup_*.png   相对同组稠密基线的加速比（>1 表示比稠密快）。基线是 implementation=dense_baseline
                  的行，SDPA 或 FA2（--dense-backend flash2）都可以；同组里两者都有时优先用 flash2。
  kv_*.png        每个 query head 的逻辑可见 KV 数，与实现无关。
同时在 <out>/data/ 下写出手动绘图用的数据（UTF-8 带 BOM，Excel / Origin 可直接打开）：
  latency_*.csv、speedup_*.csv、kv_*.csv   宽表，第一列是 length，之后每条曲线一列，与对应的图一一对应。
  all_rows_long.csv                        长表，输入 CSV 的全部行，另加 series（图例名）、group、
                                           is_reference、plotted、dense_baseline_ms、speedup_vs_dense 六列，
                                           适合 pandas / seaborn 自行筛选作图。
同一组内出现重复的 (曲线, 长度) 会报错，避免后读入的数据静默覆盖前面的结果。
check_passed=False 的行（数值对照超出容差）默认不画、不进宽表并逐条列出，--include-failed 可保留；
长表始终包含它们，用 plotted 列区分。
MSA 固定索引行的图例标出块表来源（index_source），同组内各后端应来自同一份块表。
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

REFERENCE_PORTS = {"pytorch_port", "paper_reimplementation", "attention_reimplementation"}
GROUP_FIELDS = ("suite", "device", "dtype", "heads", "kv_heads", "head_dim", "index_dim")
DENSE_PREFERENCE = ("flash2", "sdpa")
REQUIRED = {"suite", "method", "variant", "implementation", "length", "median_ms",
            "mean_attention_kv_per_query_head"}
FULL_SCOPE = "preprojected_layer_attention"
FIXED_SCOPE = "attention_with_precomputed_indices"
EXTRA_FIELDS = ("series", "group", "is_reference", "plotted", "dense_baseline_ms", "speedup_vs_dense")
MARKERS = "osD^vPX"


def load(paths):
    rows, columns = [], []
    for path in paths:
        with open(path, encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not REQUIRED <= set(reader.fieldnames or ()):
                # 例如 public_bigbird.py 的单行结果或 raw/ 下的逐次采样，格式不同，不参与分组。
                print(f"skipped {path}: not a benchmark.py summary CSV")
                continue
            columns += [name for name in reader.fieldnames if name not in columns]
            for row in reader:
                row["_source"] = str(path)
                # 改造前的旧 CSV 没有 timing_scope，全部是完整单层。
                row["timing_scope"] = row.get("timing_scope") or FULL_SCOPE
                rows.append(row)
    # index_dim 只写在 parameters 里（MSA 行）。同一个文件共享一套命令行参数，取 MSA 行的值填给整份文件。
    index_dims = {}
    for row in rows:
        for part in (row.get("parameters") or "").split(","):
            if part.startswith("index_dim="):
                index_dims[row["_source"]] = part.split("=", 1)[1]
    for row in rows:
        row["index_dim"] = index_dims.get(row["_source"], "-")
    return rows, columns


def label(row):
    # 只有 timing_scope 明确是固定索引时才加标记。改造前的旧 CSV 没有这一列，一律按完整单层处理。
    if row.get("timing_scope") != FIXED_SCOPE:
        return f"{row['method']}/{row['variant']} [{row['implementation']}]"
    source = row.get("index_source") or ""
    return (f"{row['method']}/{row['variant']} [{row['implementation']}]"
            f" (fixed idx{': ' + source if source else ''})")


def short_device(name):
    return name.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "L").replace(" ", "")


def group_tag(key):
    values = dict(zip(GROUP_FIELDS, key))
    return (f"{values['suite']}_{short_device(values['device'])}_{values['dtype']}"
            f"_h{values['heads']}g{values['kv_heads']}d{values['head_dim']}i{values['index_dim']}")


def write_wide(path, columns):
    """columns: {曲线名: {length: 数值}} → 第一列 length、每条曲线一列的宽表。缺的点留空。"""
    names = sorted(columns)
    lengths = sorted({n for points in columns.values() for n in points})
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["length", *names])
        for n in lengths:
            writer.writerow([n, *[columns[name].get(n, "") for name in names]])


def styles(names):
    """每条曲线一个固定的 (颜色, 标记)。tab20 先用深色再用浅色，20 色 × 7 种标记在 140 条以内不重复。"""
    import matplotlib.pyplot as plt
    palette = plt.get_cmap("tab20").colors
    palette = palette[0::2] + palette[1::2]
    return {name: (palette[i % len(palette)], MARKERS[i % len(MARKERS)]) for i, name in enumerate(sorted(names))}


def finish(fig, ax, lengths, path, **labels):
    """对数横轴直接标出实际长度；图例放在坐标区右侧，不遮挡曲线。"""
    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths)
    ax.set_xticklabels([str(n) for n in lengths])
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set(**labels)
    ax.grid(True, which="both", alpha=0.3)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    fig.savefig(path, dpi=160, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--include-failed", action="store_true",
                        help="Also plot rows whose numerical check failed (check_passed=False).")
    parser.add_argument("--no-figures", action="store_true",
                        help="Only export the data tables under <out>/data/ (matplotlib not needed).")
    args = parser.parse_args()
    data_dir = args.out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    rows, columns = load(args.csv)
    if not rows:
        raise SystemExit("no benchmark rows found in the given CSV files")
    if not args.no_figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

    groups = defaultdict(list)
    failed = []
    for row in rows:
        key = tuple(row[f] for f in GROUP_FIELDS)
        row.update(series=label(row), group=group_tag(key), plotted=True,
                   is_reference=row["implementation"] in REFERENCE_PORTS,
                   dense_baseline_ms="", speedup_vs_dense="")
        if row.get("check_passed") == "False" and not args.include_failed:
            row["plotted"] = False
            failed.append(row)
        groups[key].append(row)
    if failed:
        print(f"skipped {len(failed)} row(s) with check_passed=False (use --include-failed to plot them):")
        for row in failed:
            print(f"  {row['series']} L={row['length']} err={row.get('max_abs_vs_reference', '')} "
                  f"[{row['_source']}]")

    for key, group_rows in groups.items():
        tag = group_tag(key)
        title = f"{key[0]} / {key[1]} / {key[2]}, H={key[3]} G={key[4]} d={key[5]}"
        series, kv = defaultdict(dict), defaultdict(dict)
        dense_rows = defaultdict(dict)
        for row in group_rows:
            if not row["plotted"]:
                continue
            n, ms = int(row["length"]), float(row["median_ms"])
            name = row["series"]
            if n in series[name]:
                raise SystemExit(f"duplicate point {name} L={n} in group {tag}: "
                                 f"{series[name][n][2]} and {row['_source']}")
            series[name][n] = (ms, row["implementation"], row["_source"])
            kv[f"{row['method']}/{row['variant']}"][n] = float(row["mean_attention_kv_per_query_head"])
            if row["implementation"] == "dense_baseline":
                dense_rows[row["variant"]][n] = ms
        if not series:
            continue
        baseline_name = next((b for b in DENSE_PREFERENCE if b in dense_rows), None)
        dense = dense_rows.get(baseline_name, {})
        for row in group_rows:
            base = dense.get(int(row["length"]))
            if base is not None:
                row["dense_baseline_ms"] = base
                row["speedup_vs_dense"] = round(base / float(row["median_ms"]), 6)

        # 加速比只给硬件 kernel（不含基线自己和 PyTorch 参考行），与图一致。
        speedup = {name: {n: dense[n] / points[n][0] for n in points if n in dense}
                   for name, points in series.items()
                   if points[min(points)][1] != "dense_baseline" and points[min(points)][1] not in REFERENCE_PORTS}
        speedup = {name: points for name, points in speedup.items() if points}
        write_wide(data_dir / f"latency_{tag}.csv", {name: {n: p[0] for n, p in points.items()}
                                                     for name, points in series.items()})
        write_wide(data_dir / f"kv_{tag}.csv", kv)
        if speedup:
            write_wide(data_dir / f"speedup_{tag}.csv", speedup)
        if args.no_figures:
            print(f"wrote data tables for {tag} (speedup baseline: {baseline_name or 'none'})")
            continue

        style = styles(series)
        lengths = sorted({n for points in series.values() for n in points})
        fig, ax = plt.subplots(figsize=(11, 5.5))
        for name, points in sorted(series.items()):
            xs = sorted(points)
            color, marker = style[name]
            ax.plot(xs, [points[x][0] for x in xs], "--" if points[xs[0]][1] in REFERENCE_PORTS else "-",
                    color=color, marker=marker, markersize=5, label=name)
        ax.set_yscale("log")
        finish(fig, ax, lengths, args.out / f"latency_{tag}.png",
               xlabel="sequence length", ylabel="median ms (one layer)", title=title)
        plt.close(fig)

        if speedup:
            fig, ax = plt.subplots(figsize=(11, 5.5))
            for name, points in sorted(speedup.items()):
                xs = sorted(points)
                color, marker = style[name]
                ax.plot(xs, [points[x] for x in xs], color=color, marker=marker, markersize=5, label=name)
            ax.axhline(1.0, color="black", lw=0.8)
            ax.set_yscale("log")
            finish(fig, ax, lengths, args.out / f"speedup_{tag}.png", xlabel="sequence length",
                   ylabel=f"speedup vs Dense {baseline_name} (log)", title=f"hardware kernels, {title}")
            plt.close(fig)

        kv_style = styles(kv)
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, points in sorted(kv.items()):
            xs = sorted(points)
            color, marker = kv_style[name]
            ax.plot(xs, [points[x] for x in xs], color=color, marker=marker, markersize=5, label=name)
        ax.set_yscale("log")
        finish(fig, ax, lengths, args.out / f"kv_{tag}.png", xlabel="sequence length",
               ylabel="logical KV per query head", title=f"attention work, {title}")
        plt.close(fig)
        print(f"wrote figures and data tables for {tag} (speedup baseline: {baseline_name or 'none'})")

    long_fields = [name for name in columns if not name.startswith("_")]
    long_fields += [name for name in ("timing_scope", "index_dim", *EXTRA_FIELDS) if name not in long_fields]
    with open(data_dir / "all_rows_long.csv", "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=long_fields, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(f"data tables: {data_dir}")


if __name__ == "__main__":
    main()

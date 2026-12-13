"""把一个或多个 benchmark CSV 画成汇报用的图。

  python plot_results.py results/5070ti_causal.csv results/4060_causal.csv --out figures/

按 (suite, 设备, dtype, heads, kv_heads, head_dim, index_dim) 分组，不同形状的结果不会混在一张图里。
每组输出三张图：
  latency_*.png   单层延迟随长度变化（对数坐标），实线为硬件 kernel，虚线为 PyTorch 参考。
  speedup_*.png   相对同组稠密基线的加速比（>1 表示比稠密快）。基线是 implementation=dense_baseline
                  的行，SDPA 或 FA2（--dense-backend flash2）都可以；同组里两者都有时优先用 flash2。
  kv_*.png        每个 query head 的逻辑可见 KV 数，与实现无关。
同一组内出现重复的 (曲线, 长度) 会报错，避免后读入的数据静默覆盖前面的结果。
check_passed=False 的行（数值对照超出容差）默认不画并逐条列出，--include-failed 可保留。
MSA 固定索引行的图例标出块表来源（index_source），同组内各后端应来自同一份块表。
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REFERENCE_PORTS = {"pytorch_port", "paper_reimplementation", "attention_reimplementation"}
GROUP_FIELDS = ("suite", "device", "dtype", "heads", "kv_heads", "head_dim", "index_dim")
DENSE_PREFERENCE = ("flash2", "sdpa")


def load(paths):
    rows = []
    for path in paths:
        with open(path, encoding="utf8") as stream:
            for row in csv.DictReader(stream):
                row["_source"] = str(path)
                # index_dim 只写在 parameters 里（MSA 行），其他方法沿用文件内 MSA 的值以免拆组。
                row["index_dim"] = ""
                rows.append(row)
    # 同一个文件共享一套命令行参数，从 MSA 行取 index_dim 填给整份文件。
    index_dims = {}
    for row in rows:
        for part in row.get("parameters", "").split(","):
            if part.startswith("index_dim="):
                index_dims[row["_source"]] = part.split("=", 1)[1]
    for row in rows:
        row["index_dim"] = index_dims.get(row["_source"], "-")
    return rows


def label(row):
    source = row.get("index_source", "")
    scope = ("" if row.get("timing_scope", "").startswith("preprojected")
             else f" (fixed idx{': ' + source if source else ''})")
    return f"{row['method']}/{row['variant']} [{row['implementation']}]{scope}"


def short_device(name):
    return name.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "L").replace(" ", "")


def group_tag(key):
    values = dict(zip(GROUP_FIELDS, key))
    return (f"{values['suite']}_{short_device(values['device'])}_{values['dtype']}"
            f"_h{values['heads']}g{values['kv_heads']}d{values['head_dim']}i{values['index_dim']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--include-failed", action="store_true",
                        help="Also plot rows whose numerical check failed (check_passed=False).")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    failed = []
    for row in load(args.csv):
        if row.get("check_passed") == "False" and not args.include_failed:
            failed.append(row)
            continue
        groups[tuple(row[f] for f in GROUP_FIELDS)].append(row)
    if failed:
        print(f"skipped {len(failed)} row(s) with check_passed=False (use --include-failed to plot them):")
        for row in failed:
            print(f"  {label(row)} L={row['length']} err={row.get('max_abs_vs_reference', '')} "
                  f"[{row['_source']}]")

    for key, rows in groups.items():
        tag = group_tag(key)
        title = f"{key[0]} / {key[1]} / {key[2]}, H={key[3]} G={key[4]} d={key[5]}"
        series, kv = defaultdict(dict), defaultdict(dict)
        dense_rows = defaultdict(dict)
        for row in rows:
            n, ms = int(row["length"]), float(row["median_ms"])
            name = label(row)
            if n in series[name]:
                raise SystemExit(f"duplicate point {name} L={n} in group {tag}: "
                                 f"{series[name][n][2]} and {row['_source']}")
            series[name][n] = (ms, row["implementation"], row["_source"])
            kv[f"{row['method']}/{row['variant']}"][n] = float(row["mean_attention_kv_per_query_head"])
            if row["implementation"] == "dense_baseline":
                dense_rows[row["variant"]][n] = ms

        fig, ax = plt.subplots(figsize=(9, 5.5))
        for name, points in sorted(series.items()):
            xs = sorted(points)
            style = "--" if points[xs[0]][1] in REFERENCE_PORTS else "-"
            ax.plot(xs, [points[x][0] for x in xs], style, marker="o", label=name)
        ax.set(xscale="log", yscale="log", xlabel="sequence length", ylabel="median ms (one layer)", title=title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
        fig.tight_layout()
        fig.savefig(args.out / f"latency_{tag}.png", dpi=160)
        plt.close(fig)

        baseline_name = next((b for b in DENSE_PREFERENCE if b in dense_rows), None)
        if baseline_name:
            dense = dense_rows[baseline_name]
            fig, ax = plt.subplots(figsize=(9, 5.5))
            for name, points in sorted(series.items()):
                first = points[min(points)]
                if first[1] == "dense_baseline" or first[1] in REFERENCE_PORTS:
                    continue
                xs = [x for x in sorted(points) if x in dense]
                ax.plot(xs, [dense[x] / points[x][0] for x in xs], marker="o", label=name)
            ax.axhline(1.0, color="black", lw=0.8)
            ax.set(xscale="log", xlabel="sequence length", ylabel=f"speedup vs Dense {baseline_name}",
                   title=f"hardware kernels, {title}")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(args.out / f"speedup_{tag}.png", dpi=160)
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        for name, points in sorted(kv.items()):
            xs = sorted(points)
            ax.plot(xs, [points[x] for x in xs], marker="o", label=name)
        ax.set(xscale="log", yscale="log", xlabel="sequence length", ylabel="logical KV per query head",
               title=f"attention work, {title}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(args.out / f"kv_{tag}.png", dpi=160)
        plt.close(fig)
        print(f"wrote figures for {tag} (speedup baseline: {baseline_name or 'none'})")


if __name__ == "__main__":
    main()

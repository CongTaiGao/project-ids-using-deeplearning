import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def _open_figure(path):
    path = Path(path).resolve()
    if os.name == "nt":
        try:
            os.startfile(str(path))
            return True
        except OSError:
            return False

    if shutil.which("explorer.exe") and shutil.which("wslpath"):
        try:
            windows_path = subprocess.check_output(
                ["wslpath", "-w", str(path)], text=True
            ).strip()
            subprocess.Popen(
                ["explorer.exe", windows_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return True
        except (OSError, subprocess.CalledProcessError):
            pass

    if shutil.which("xdg-open"):
        try:
            subprocess.Popen(
                ["xdg-open", str(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return True
        except OSError:
            pass
    return False


def _present_figure(
    figure, output=None, show=True, dpi=200, bbox_inches="tight", prefix="plot_"
):
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        save_options = {"dpi": dpi}
        if bbox_inches is not None:
            save_options["bbox_inches"] = bbox_inches
        figure.savefig(output, **save_options)

    if not show:
        plt.close(figure)
        return

    backend = plt.get_backend().lower()
    if backend in {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}:
        if output is None:
            with tempfile.NamedTemporaryFile(
                prefix=prefix, suffix=".png", delete=False
            ) as temp_file:
                output = Path(temp_file.name)
            figure.savefig(output, dpi=dpi, bbox_inches="tight")
        if not _open_figure(output):
            print(f"Không mở được trình xem ảnh; biểu đồ đã lưu tại {output}")
        plt.close(figure)
        return

    plt.show()


def plot_request_lengths(request_lengths, max_len):
    _fig, axis = plt.subplots(figsize=(9, 4.5))
    sns.histplot(request_lengths, bins=60, ax=axis, color="#4C72B0")
    axis.axvline(
        max_len, color="red", linestyle="--", label=f"MAX_LEN = {max_len}"
    )
    axis.set_title("Phân bố độ dài chuỗi normalized_request")
    axis.set_xlabel("Số ký tự")
    axis.set_ylabel("Số lượng request")
    axis.legend()
    plt.tight_layout()
    _present_figure(_fig)


def plot_character_frequency(top20):
    _fig, axis = plt.subplots(figsize=(10, 4.5))
    sns.barplot(
        data=top20,
        x="Ký tự",
        y="Số lần xuất hiện",
        ax=axis,
        color="#55A868",
    )
    axis.set_title(
        "Top 20 ký tự xuất hiện nhiều nhất trong normalized_request"
    )
    axis.set_xlabel("Ký tự")
    axis.set_ylabel("Số lần xuất hiện")
    plt.tight_layout()
    _present_figure(_fig)


def plot_label_balance(benign_count, attack_count):
    counts = [int(benign_count), int(attack_count)]
    _fig, axis = plt.subplots(figsize=(5, 4.5))
    sns.barplot(
        x=["Benign", "Attack"],
        y=counts,
        ax=axis,
        palette=["#4C72B0", "#C44E52"],
    )
    axis.set_title("Tỷ lệ Benign / Attack sau tiền xử lý")
    axis.set_ylabel("Số lượng request")
    for index, value in enumerate(counts):
        axis.text(
            index,
            value,
            f"{value:,}".replace(",", "."),
            ha="center",
            va="bottom",
        )
    plt.tight_layout()
    _present_figure(_fig)


def plot_training_history(history, split_no, seed, clip_norm=None, output_dir=None, show=True):
    if history is None or history.empty:
        print(
            f"Chưa có lịch sử MSLG-CAE cho split {split_no}; "
            "hãy chạy baseline trước."
        )
        return

    print(f"MSLG-CAE | Split {split_no} | Seed {seed}")
    plots = (
        (
            "Hội tụ Total Loss trên Train và Validation",
            "Total Loss",
            (
                ("L_total", "Train Total Loss", "-"),
                ("Val Total", "Validation Total Loss", "--"),
            ),
        ),
        (
            "Global Gradient Norm trước Gradient Clipping",
            "Gradient Norm",
            (("G_total", "Global gradient norm", "-"),),
        ),
        (
            "Gradient Norm của các thành phần Loss trên Encoder",
            "Gradient Norm",
            (
                ("G_rec", "Reconstruction gradient", "-"),
                ("G_con", "Consistency gradient", "--"),
            ),
        ),
    )
    for index, (title, ylabel, curves) in enumerate(plots):
        plt.figure(figsize=(8, 5))
        for column, label, style in curves:
            plt.plot(history["Epoch"], history[column], style, label=label)
        if index == 1 and clip_norm is not None:
            plt.axhline(
                clip_norm,
                color="red",
                linestyle="--",
                label="Clipping threshold",
            )
        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.yscale("log")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        output = (
            output_dir / ("loss.png", "gradient_norm.png", "loss_gradients.png")[index]
            if output_dir is not None
            else None
        )
        _present_figure(plt.gcf(), output=output, show=show, prefix="loss_")


def plot_baseline_metrics(test_stats, model_names, output_dir=None, show=True):
    colors = sns.color_palette("Blues", n_colors=len(model_names) + 2)[2:]
    hatches = ("", "//", "", "", "//", "")
    for pair in (("Precision", "Recall"), ("F1", "F2"), ("AUROC", "AUPRC")):
        figure, axes = plt.subplots(1, 2, figsize=(14, 5))
        for axis, metric in zip(axes, pair):
            bars = axis.bar(
                model_names,
                test_stats[(metric, "mean")],
                yerr=test_stats[(metric, "std")].fillna(0),
                capsize=4,
                color=colors,
                edgecolor="black",
                linewidth=1,
                error_kw={
                    "ecolor": "black",
                    "elinewidth": 1.2,
                    "capthick": 1.2,
                },
            )
            for bar, hatch in zip(bars, hatches):
                bar.set_hatch(hatch)
            axis.set(
                title=f"{metric} (mean ± std)",
                ylabel="Giá trị",
                ylim=(0.85, 1.0),
                yticks=np.arange(0.85, 1.001, 0.05),
            )
            axis.set_yticks(np.arange(0.85, 1.001, 0.01), minor=True)
            axis.tick_params(axis="x", bottom=False, labelbottom=False)
            axis.grid(axis="y", which="major", alpha=0.25)
            axis.grid(axis="y", which="minor", alpha=0.10, linewidth=0.5)
        figure.legend(
            list(bars),
            model_names,
            loc="lower center",
            ncol=len(model_names),
            frameon=False,
            fontsize=9,
            handlelength=2.2,
            handleheight=1.2,
            columnspacing=1.2,
        )
        figure.tight_layout(rect=(0, 0.12, 1, 1))
        output = (
            output_dir / f"baseline_{pair[0]}_{pair[1]}.png"
            if output_dir is not None
            else None
        )
        _present_figure(figure, output=output, show=show, prefix="baseline_")

    figure, axes = plt.subplots(2, 3, figsize=(16, 9))
    for axis, name in zip(axes.flat, model_names):
        values = [
            test_stats.loc[name, (cm_name, "mean")]
            for cm_name in ("TN", "FP", "FN", "TP")
        ]
        stds = [
            test_stats.loc[name, (cm_name, "std")]
            for cm_name in ("TN", "FP", "FN", "TP")
        ]
        labels = [
            (
                f"{cm_name}\n{value:.1f} ± {std:.1f}"
                if pd.notna(std)
                else f"{cm_name}\n{value:.1f} (1 split)"
            )
            for cm_name, value, std in zip(
                ("TN", "FP", "FN", "TP"), values, stds
            )
        ]
        sns.heatmap(
            np.array(values).reshape(2, 2),
            annot=np.array(labels).reshape(2, 2),
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=("Benign", "Attack"),
            yticklabels=("Benign", "Attack"),
            ax=axis,
        )
        axis.set(title=name, xlabel="Dự đoán", ylabel="Thực tế")
    plt.tight_layout()
    output = output_dir / "baseline_confusion.png" if output_dir is not None else None
    _present_figure(figure, output=output, show=show, prefix="baseline_confusion_")


def plot_ablation_tsne(ablation_data, config_names=None, output=None, show=True):
    from pathlib import Path

    from matplotlib import font_manager
    from matplotlib.text import Text

    if config_names is None:
        config_names = ("MS-CAE", "MSLG-CAE", "MSLG-CAE + L_con + L_sparse")
    if not all(name in ablation_data for name in config_names):
        print(
            "Chưa có latent ablation. Hãy chạy Ablation Study "
            "trước để trích C1/C2/C3."
        )
        return

    first = ablation_data[config_names[0]]
    labels = np.asarray(first["y"])
    split_no, seed = first["split"], first["seed"]
    split_seed = first["split_seed"]
    projected = []
    for config_name in config_names:
        z = np.asarray(ablation_data[config_name]["z"])
        z = StandardScaler().fit_transform(z)
        z = PCA(
            n_components=min(30, z.shape[1], len(z) - 1),
            svd_solver="full",
        ).fit_transform(z)
        projected.append(
            TSNE(
                n_components=2,
                perplexity=min(30, (len(z) - 1) / 3),
                init="pca",
                learning_rate="auto",
                max_iter=1000,
                random_state=split_seed,
                n_jobs=2,
            ).fit_transform(z)
        )

    panel_names = (
        "(a) MS-CAE",
        "(b) MS-CAE + cổng",
        "(c) MSLG-CAE + $L_{con}$ + $L_{sparse}$",
    )
    font_family = "serif"
    font_dir = Path.home() / ".local" / "share" / "fonts" / "thesis-times"
    for font_path in font_dir.glob("*.TTF"):
        font_manager.fontManager.addfont(str(font_path))
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
        font_family = "Times New Roman"
    except ValueError:
        pass
    figure = plt.figure(figsize=(7.2, 6.7), facecolor="white")
    grid = figure.add_gridspec(
        2, 4, left=0.09, right=0.98, bottom=0.09, top=0.88,
        hspace=0.70, wspace=0.90,
    )
    axes = [
        figure.add_subplot(grid[0, :2]),
        figure.add_subplot(grid[0, 2:]),
        figure.add_subplot(grid[1, 1:3]),
    ]
    order = np.random.default_rng(split_seed).permutation(len(labels))
    colors = np.where(labels[order] == 0, "#2378b5", "#d4554d")
    for axis, title, xy in zip(axes, panel_names, projected):
        axis.scatter(
            xy[order, 0], xy[order, 1], c=colors,
            s=8, alpha=0.65, linewidths=0, rasterized=True,
        )
        axis.set(title=title, xlabel="t-SNE 1", ylabel="t-SNE 2")
        axis.title.set_fontsize(12)
        axis.xaxis.label.set_fontsize(11)
        axis.yaxis.label.set_fontsize(11)
        axis.tick_params(labelsize=10)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(alpha=0.16, linewidth=0.5)
        axis.set_axisbelow(True)
        axis.margins(0.06)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=color, markersize=5, label=label)
        for color, label in (
            ("#2378b5", f"Mẫu thường (n = {(labels == 0).sum()})"),
            (
                "#d4554d",
                f"Mẫu tấn công (n = {(labels == 1).sum():,})".replace(",", "."),
            ),
        )
    ]
    figure.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.985),
        ncol=2, frameon=False, fontsize=12,
    )
    for text in figure.findobj(match=Text):
        text.set_fontfamily(font_family)
    _present_figure(
        figure, output=output, show=show, dpi=330, bbox_inches=None,
        prefix=f"tsne_split{split_no}_seed{seed}_",
    )

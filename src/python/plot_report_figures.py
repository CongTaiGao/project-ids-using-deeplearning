"""Vẽ các hình của docs/report/Baocao.docx từ kết quả đã lưu, khổ in A4 (rộng tối đa 15,5 cm).

Không huấn luyện hay chấm điểm lại. Nguồn dữ liệu:
  - Hình 4.1–4.6 : results_w11_GK_02 (năm lần chia, sáu mô hình)
  - Hình 4.7–4.11: results_w11_GK_01 (điểm thô cắt bỏ, lần chia 1); chuẩn hóa điểm, KDE, ngưỡng dùng lại
                   src/python/week11 và week12
  - Hình 4.12–4.14: đặc trưng ẩn trích từ models/default/ablation (lần chia 1, seed 986923), đã lưu ở
                   docs/report/figures/tsne_latent_split1_seed986923.npz
Hình 3.1, 3.2 là sơ đồ, không dùng số liệu thực nghiệm.

Cách chạy (từ thư mục gốc repo):
    python src/python/plot_report_figures.py [tên nhóm: so_do loss metric cm kde tsne]
Ghi ra docs/report/figures/*.svg (vector) và *.png (300 dpi).
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "report" / "figures"
W11 = ROOT / "docs" / "logs" / "week11" / "results" / "sv1_results"
GK01, GK02 = W11 / "results_w11_GK_01", W11 / "results_w11_GK_02"
CM = 1 / 2.54
# Cặp xanh/cam khác nhau cả sắc độ lẫn độ sáng, vẫn phân biệt được khi in đen trắng.
XANH, CAM, LUC, MUC, XAM = "#1f5fa8", "#d9702b", "#2a9d74", "#1a1a1a", "#8a8a8a"

plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix", "svg.fonttype": "path",
    "font.size": 11.5, "axes.labelsize": 12, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
    "legend.fontsize": 11.5, "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
})


def vn(x, n=4):
    s = f"{x:,.{n}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def luu(fig, ten):
    fig.savefig(OUT / f"{ten}.svg")
    fig.savefig(OUT / f"{ten}.png", dpi=300)
    plt.close(fig)
    print("  ", ten)


# ------------------------------------------------------------------ sơ đồ Chương 3
def _khung(rong, cao):
    fig = plt.figure(figsize=(rong * CM, cao * CM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, rong), ylim=(0, cao))
    ax.axis("off")
    return fig, ax


def _hop(ax, x, y, w, h, dau, dong=(), dam=False, fs=11, nen="#eaf1fa"):
    mau = "white" if dam else "#12304f"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.15", lw=1.2,
                                ec="#12304f", fc="#1b3f66" if dam else nen, zorder=3))
    dau = [dau] if isinstance(dau, str) else dau
    n, buoc = len(dau) + len(dong), 0.50
    y0 = y + h / 2 + (n - 1) * buoc / 2
    for i, t in enumerate([*dau, *dong]):
        ax.text(x + w / 2, y0 - i * buoc, t, ha="center", va="center", color=mau, zorder=4,
                fontsize=fs if i < len(dau) else fs - 0.5, fontweight="bold" if i < len(dau) else "normal")


def _mui(ax, diem, net=False, dau=True):
    kw = dict(color="#5a6b7b" if net else "#12304f", lw=1.3, ls=(0, (4, 2.2)) if net else "-", zorder=2)
    xs, ys = zip(*diem)
    if dau:
        # thu ngắn đoạn cuối để thân nét không lòi ra khỏi đầu mũi tên
        d = np.subtract(diem[-1], diem[-2]); d = d / np.hypot(*d)
        xs, ys = (*xs[:-1], xs[-1] - 0.2 * d[0]), (*ys[:-1], ys[-1] - 0.2 * d[1])
        g = np.array([-d[1], d[0]]) * 0.11
        c = np.array(diem[-1]); b = c - 0.26 * d
        ax.add_patch(plt.Polygon([c, b + g, b - g], fc=kw["color"], ec="none", zorder=5))
    ax.plot(xs, ys, solid_capstyle="butt", **kw)


def ve_so_do():
    # Hình 3.1: nét liền = suy diễn (phát hiện), nét đứt = huấn luyện
    fig, ax = _khung(15.5, 9.6)
    t = lambda x, y, s, **k: ax.text(x, y, s, **{"fontsize": 10.5, "color": "#12304f", "ha": "center", "va": "center", **k})
    ax.add_patch(FancyBboxPatch((2.12, 5.25), 10.62, 3.5, boxstyle="round,pad=0,rounding_size=0.2", lw=1,
                                ec="#7f9dbb", fc="#f6f9fd", zorder=1))
    t(7.4, 8.42, "Mã hóa và tái tạo", fontsize=11.5, fontweight="bold")
    y, h, g = 5.9, 1.9, 6.85
    _hop(ax, 0.05, y, 1.55, h, "Yêu cầu", ["gốc x"])
    _hop(ax, 2.35, y, 1.55, h, "Nhúng", ["ký tự"])
    _hop(ax, 4.45, y, 1.95, h, "Mã hóa", ["CNN", "đa tỉ lệ"])
    _hop(ax, 6.95, 5.6, 3.2, 2.5, "Cổng ẩn", [r"$h = \mathrm{mean}(Z)$", r"$g = \sigma(W_g h + b_g)$", r"$\tilde{Z} = g \odot Z$"], dam=True)
    _hop(ax, 10.7, y, 1.8, h, "Giải mã", ["logit", "ký tự"])
    _hop(ax, 13.2, 5.6, 2.28, 2.5, "Đầu ra", ["s(x) so với T*", "thường /", "bất thường"])
    for a, b in ((1.6, 2.35), (3.9, 4.45), (6.4, 6.95), (10.15, 10.7), (12.5, 13.2)):
        _mui(ax, [(a, g), (b, g)])
    _mui(ax, [(0.82, 7.8), (0.82, 9.05), (14.35, 9.05), (14.35, 8.1)])
    t(7.4, 9.33, "Yêu cầu gốc dùng để tính điểm")
    # huấn luyện
    _hop(ax, 1.45, 2.9, 3.9, 1.2, "Che bằng UNK", ["Hai phiên bản độc lập"], fs=10.5)
    _mui(ax, [(0.45, 5.9), (0.45, 3.5), (1.45, 3.5)], net=True)
    _mui(ax, [(3.12, 4.1), (3.12, 5.9)], net=True)
    t(3.3, 4.7, r"$x^{(1)},\ x^{(2)}$", ha="left", fontsize=11)
    X, WL = 10.35, 4.1
    _hop(ax, X, 3.4, WL, 1.15, "Mất mát tái tạo", [r"$L_{rec}(R(x^{(1)}),\ x)$"])
    _hop(ax, X, 2.0, WL, 1.15, "Mất mát nhất quán", [r"$L_{con}(\tilde{Z}^{(1)},\ \tilde{Z}^{(2)})$"])
    _hop(ax, X, 0.6, WL, 1.15, "Điều chuẩn cổng", [r"$L_{sparse}(g^{(1)})$"])
    _mui(ax, [(11.6, 5.9), (11.6, 4.55)], net=True)
    t(11.45, 4.9, r"$R(x^{(1)})$", ha="right", fontsize=11)
    _mui(ax, [(8.0, 5.6), (8.0, 2.575), (X, 2.575)], net=True)
    _mui(ax, [(8.0, 2.575), (8.0, 1.175), (X, 1.175)], net=True)
    t(9.1, 2.95, r"$\tilde{Z}^{(1)},\ \tilde{Z}^{(2)}$", fontsize=11)
    t(9.1, 1.5, r"$g^{(1)}$", fontsize=11)
    # lan truyền ngược và mục tiêu tái tạo
    for yy in (3.975, 2.575, 1.175):
        _mui(ax, [(X + WL, yy), (14.8, yy)], net=True, dau=False)
    _mui(ax, [(14.8, 3.975), (14.8, 0.36), (6.0, 0.36), (6.0, 5.25)], net=True)
    for k, chu in enumerate(("Lan truyền ngược", "mất mát", "có trọng số")):
        t(5.85, 2.3 - 0.45 * k, chu, ha="right", va="baseline")
    _mui(ax, [(0.45, 3.5), (0.45, 0.06), (15.25, 0.06), (15.25, 4.92), (13.4, 4.92), (13.4, 4.55)], net=True)
    t(2.6, 0.33, "x làm mục tiêu tái tạo")
    luu(fig, "hinh_3_1")

    # Hình 3.2
    fig, ax = _khung(15.5, 17.0)
    giai_doan = [
        ("Chuẩn bị dữ liệu", [("SR-BH 2020", ["Dòng yêu cầu", "HTTP và nhãn"]), ("Làm sạch", ["Chuẩn hóa chuỗi,", "loại trùng và", "xung đột nhãn"]),
                              ("Chia theo nhóm", ["Theo phần đầu", "của chuỗi thành", "Train / Val / Test"]), ("Mã hóa ký tự", ["Từ điển xây từ mẫu", "thường của Train"])]),
        ("Huấn luyện mô hình", [("Mẫu thường Train", ["Tạo hai phiên bản", "nhiễu độc lập"]), ("MSLG-CAE", ["Đa tỉ lệ và cổng ẩn", r"$\tilde{Z} = g \odot Z$"]),
                                ("Mất mát tổng", [r"$L_{rec} + \lambda_{con}L_{con}$", r"$+\ \lambda_{sparse}L_{sparse}$"]), ("Cập nhật mô hình", ["Adam và lan truyền", "ngược đạo hàm"])]),
        ("Chọn mô hình và ngưỡng", [(["Validation", "mẫu thường"], ["Mất mát tổng", "để chọn trạng thái"]), ("Mô hình đã chọn", ["Trạng thái có", "mất mát nhỏ nhất"]),
                                    ("Validation có nhãn", ["Chấm điểm", "mẫu thường và", "mẫu tấn công"]), ("Chọn ngưỡng T*", ["Tối đa F1", "với FPR ≤ 10%"])]),
        ("Phát hiện và đánh giá", [("Tập kiểm thử", ["Chấm điểm bằng", "mô hình đã chọn"]), ("Điểm bất thường", ["Tổng hợp lỗi tái tạo", "cho từng yêu cầu"]),
                                   ("Phân loại theo T*", ["Bất thường khi", "s(x) ≥ T*"]), ("Đánh giá", ["Dự đoán và điểm", "so với nhãn Test"])]),
    ]
    H, kc, w, gap = 3.75, 0.6, 3.36, 0.55
    for i, (ten, cac_hop) in enumerate(giai_doan):
        y = 17.0 - 0.05 - (i + 1) * H - i * kc
        ax.add_patch(FancyBboxPatch((0.05, y), 15.4, H, boxstyle="round,pad=0,rounding_size=0.2", lw=1, ec="#7f9dbb", fc="#fbfcfe", zorder=1))
        ax.add_patch(plt.Circle((0.6, y + H - 0.55), 0.3, fc="#1b3f66", ec="none", zorder=3))
        ax.text(0.6, y + H - 0.56, str(i + 1), color="white", ha="center", va="center", fontsize=11.5, fontweight="bold", zorder=4)
        ax.text(1.1, y + H - 0.55, ten, color="#12304f", va="center", fontsize=13, fontweight="bold")
        for j, (dau, dong) in enumerate(cac_hop):
            x = 0.21 + j * (w + gap)
            _hop(ax, x, y + 0.3, w, 2.3, dau, dong, fs=11)
            if j:
                _mui(ax, [(x - gap, y + 1.45), (x, y + 1.45)])
        if i:
            _mui(ax, [(7.75, y + H + kc), (7.75, y + H)])
    luu(fig, "hinh_3_2")


# ------------------------------------------------------------------ RQ1
def ve_loss():
    h = pd.read_csv(GK02 / "mslg_c3_benign_split_986923_seed_986923_history.csv")
    fig, ax = plt.subplots(figsize=(15 * CM, 8.6 * CM), layout="constrained")
    for cot, ten, mau, net, mk in (("L_total", "Tập huấn luyện", XANH, "-", "o"), ("Val Total", "Tập xác thực (mẫu thường)", CAM, "--", "s")):
        ax.plot(h["Epoch"], h[cot], net, color=mau, lw=2, marker=mk, ms=4.5, label=ten)
    k = h["Val Total"].idxmin()
    ax.annotate(f"thấp nhất {vn(h['Val Total'][k])} ở vòng {int(h['Epoch'][k])}", (h["Epoch"][k], h["Val Total"][k]), xytext=(24.3, 0.00098),
                ha="center", va="center", fontsize=11.5, arrowprops=dict(arrowstyle="-", color="#444444", lw=0.9))
    ax.set(xlabel="Vòng huấn luyện", ylabel="Mất mát tổng (thang log)", yscale="log", xlim=(0.3, 30.7), ylim=(0.0007, 1.1))
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.grid(alpha=0.35, lw=0.6)
    ax.legend(frameon=False, loc="upper right")
    luu(fig, "hinh_4_01_mat_mat")


TEN = [("MSLG-CAE", "MSLG-CAE"), ("CNN-AE", "CNN-AE"), ("LSTM-AE", "LSTM-AE"), ("Isolation Forest", "IF"),
       ("One-Class SVM", "OCSVM"), ("LOF", "LOF")]


def _test():
    d = pd.read_csv(GK02 / "five_seed_results.csv")
    d = d[d["Tập"] == "Test"]
    assert (d.groupby("Model").size() == 5).all()
    return d.groupby("Model").agg({c: ["mean", "std"] for c in ("Precision", "Recall", "F1", "AUROC", "AUPRC", "TN", "FP", "FN", "TP")})


def ve_metric():
    """Đồ thị điểm: trục không cần bắt đầu từ 0 mà không gợi sai tỷ lệ như cột; cùng một thang cho cả năm hình."""
    s = _test()
    for i, m in enumerate(("Recall", "F1", "AUROC"), 2):
        fig, ax = plt.subplots(figsize=(15 * CM, 6.1 * CM), layout="constrained")
        for y, (khoa, ten) in enumerate(TEN):
            tb, sd = s.loc[khoa, (m, "mean")], s.loc[khoa, (m, "std")]
            chinh = khoa == "MSLG-CAE"
            ax.errorbar(tb, y, xerr=sd, fmt="D" if chinh else "o", ms=6 if chinh else 5, color=CAM if chinh else XANH,
                        ecolor=MUC, elinewidth=1.3, capsize=6, capthick=1.3, zorder=3)
            ax.text(1.004, y, f"{vn(tb)} ± {vn(sd)}", va="center", fontsize=11.5, fontweight="bold" if chinh else "normal")
        ax.set_yticks(range(6), [t for _, t in TEN])
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.set(xlim=(0.87, 1.0), ylim=(5.6, -0.6), xlabel=f"{m} trên tập kiểm thử")
        ax.set_xticks(np.arange(0.88, 1.001, 0.02))
        ax.xaxis.set_major_formatter(lambda v, _: vn(v, 2))
        ax.grid(alpha=0.4, lw=0.6)
        ax.tick_params(axis="y", length=0)
        luu(fig, f"hinh_4_{i:02d}_{m.lower()}")


def ve_cm():
    s = _test()
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("x", ["#ffffff", "#8fb4dc"])
    for so, ten_hinh, nhom in ((5, "hoc_sau", TEN[:3]), (6, "hoc_may", TEN[3:])):
        fig, axes = plt.subplots(1, 3, figsize=(15.5 * CM, 6.6 * CM), layout="constrained")
        for k, (ax, (khoa, ten)) in enumerate(zip(axes, nhom)):
            tb = np.array([[s.loc[khoa, (c, "mean")] for c in r] for r in (("TN", "FP"), ("FN", "TP"))])
            sd = np.array([[s.loc[khoa, (c, "std")] for c in r] for r in (("TN", "FP"), ("FN", "TP"))])
            ax.imshow(tb, cmap=cmap, vmin=0, vmax=40000)
            for i in range(2):
                for j in range(2):
                    c = (("TN", "FP"), ("FN", "TP"))[i][j]
                    ax.text(j, i - 0.27, c, ha="center", va="center", fontsize=11.5, fontweight="bold")
                    ax.text(j, i + 0.02, vn(tb[i, j], 1), ha="center", va="center", fontsize=12)
                    ax.text(j, i + 0.29, f"± {vn(sd[i, j], 1)}", ha="center", va="center", fontsize=11)
            # Căn theo đường chân chữ để hai nhãn thẳng hàng dù chữ có dấu hoặc chữ g
            ax.set_xticks([0, 1], ["Thường", "Tấn công"], va="baseline")
            ax.set_yticks([0, 1], ["Thường", "Tấn công"] if k == 0 else ["", ""], rotation=90,
                          rotation_mode="anchor", ha="center", va="baseline")
            ax.tick_params(length=0)
            ax.tick_params(axis="x", pad=14)
            ax.tick_params(axis="y", pad=6)
            ax.axhline(0.5, color="#444444", lw=0.8); ax.axvline(0.5, color="#444444", lw=0.8)
            for sp in ax.spines.values():
                sp.set_visible(True)
            ax.set_title(ten, fontsize=12.5, fontweight="bold")
        axes[0].set_ylabel("Nhãn thực tế")
        fig.supxlabel("Nhãn dự đoán", fontsize=12)
        luu(fig, f"hinh_4_{so:02d}_nham_lan_{ten_hinh}")


# ------------------------------------------------------------------ RQ3
CAU_HINH = [("ab_C1_Baseline", "MS-CAE"), ("ab_C2_Gate", "MS-CAE + cổng"), ("ab_C3_L_con", "MSLG-CAE + $L_{con}$ + $L_{sparse}$")]


def ve_kde():
    sys.path[:0] = [str(ROOT / "src/python/week12"), str(ROOT / "src/python/week11")]
    from kde_loss_thuan_va_ket_hop import do_mot
    from kde_anomaly_score import co_payload_theo_id, mat_do
    ket = []
    for tep, ten in CAU_HINH:
        z = np.load(GK01 / f"raw_scores_ablation_split1_{tep}.npz")
        ket.append((ten, z["test_ids"], *do_mot(z)))
    trai, phai = min(k[3][3].min() for k in ket) - 0.1, max(k[3][3].max() for k in ket) + 0.1
    truc_x = "Điểm bất thường đã chuẩn hóa (thang log có dấu)"

    def khung(cao):
        fig, ax = plt.subplots(figsize=(15 * CM, 7.6 * CM), layout="constrained")
        ax.set(xlim=(trai, phai), ylim=(0, cao), xlabel=truc_x, ylabel="Mật độ")
        ax.set_yticks(np.arange(0, cao, 0.2))
        ax.yaxis.set_major_formatter(lambda v, _: vn(v, 1))
        ax.grid(alpha=0.35, lw=0.6)
        return fig, ax

    def nguong(ax, t, cao):
        ax.axvline(t, color=MUC, lw=1.5, ls=(0, (5, 3)))
        ax.text(t + 0.1, cao * 0.95, "ngưỡng T*", fontsize=12, va="center")

    def duong(ax, luoi, f, mau, net, nhan, alpha=0.22):
        ax.fill_between(luoi, f, color=mau, alpha=alpha, lw=0)
        ax.plot(luoi, f, color=mau, ls=net, lw=2, label=nhan)

    cao = max(k[3][4].max() for k in ket) * 1.08
    for so, (ten, _, _, (_, _, t, luoi, fb, fa, _, _)) in enumerate(ket, 7):
        fig, ax = khung(cao)
        duong(ax, luoi, fb, XANH, "-", "Mẫu thường")
        duong(ax, luoi, fa, CAM, (0, (6, 1.5)), "Mẫu tấn công")
        nguong(ax, t, cao)
        ax.legend(frameon=False, loc="upper right", handlelength=2.6)
        luu(fig, f"hinh_4_{so:02d}_kde_{so - 6}")

    nhom_ve = []
    for ten, ids, _, (vt, yt, t, luoi, _, _, _, _) in ket[1:]:
        pay = np.zeros(len(yt), bool)
        i0 = np.flatnonzero(yt == 0)
        pay[i0] = co_payload_theo_id(ids[i0], yt[i0])
        nhom_ve.append((t, luoi, [(mat_do(vt[m], luoi), int(m.sum())) for m in ((yt == 0) & ~pay, (yt == 0) & pay, yt == 1)]))
        print("   vượt ngưỡng:", ten, [round(float((vt[m] >= t).mean()), 4) for m in ((yt == 0) & ~pay, (yt == 0) & pay, yt == 1)])
    cao = max(f.max() for _, _, n in nhom_ve for f, _ in n) * 1.08
    for so, (t, luoi, n) in enumerate(nhom_ve, 10):
        fig, ax = khung(cao)
        for (f, sl), mau, net, nhan in zip(n, (XANH, LUC, CAM), ("-", (0, (1.2, 1.2)), (0, (6, 1.5))),
                                           ("Thường, không có chuỗi tấn công", "Thường, có chuỗi tấn công", "Tấn công")):
            duong(ax, luoi, f, mau, net, f"{nhan} (n = {vn(sl, 0)})", 0.15)
        nguong(ax, t, cao)
        ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.93), handlelength=2.6)
        luu(fig, f"hinh_4_{so:02d}_kde_nhom_{so - 9}")


def ve_tsne():
    """Chiếu riêng từng cấu hình, cùng tham số với visualization.plot_ablation_tsne."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    d = np.load(OUT / "tsne_latent_split1_seed986923.npz")
    y, seed = d["y"], int(d["split_seed"])
    thu_tu = np.random.default_rng(seed).permutation(len(y))
    for so, k in enumerate(("c1_z", "c2_z", "c3_z"), 12):
        z = PCA(n_components=30, svd_solver="full").fit_transform(StandardScaler().fit_transform(d[k]))
        xy = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", max_iter=1000,
                  random_state=seed, n_jobs=2).fit_transform(z)
        fig, ax = plt.subplots(figsize=(10.4 * CM, 10.2 * CM), layout="constrained")
        # vẽ xen kẽ theo từng khối ngẫu nhiên để không lớp nào che hẳn lớp kia
        for khoi in np.array_split(thu_tu, 40):
            for lop, mau, mk, s in ((1, "#e8a071", "o", 17), (0, "#143f73", "^", 21)):
                i = khoi[y[khoi] == lop]
                ax.scatter(xy[i, 0], xy[i, 1], c=mau, marker=mk, s=s, linewidths=0.3, edgecolors="white")
        ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.3, lw=0.6)
        fig.legend(handles=[Line2D([], [], marker=m, ls="", color=c, ms=7.5, label=f"{t} (n = {vn((y == l).sum(), 0)})")
                            for l, c, m, t in ((0, "#143f73", "^", "Mẫu thường"), (1, "#e8a071", "o", "Mẫu tấn công"))],
                   loc="outside upper center", ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.2)
        luu(fig, f"hinh_4_{so:02d}_tsne_{so - 11}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    viec = {"so_do": ve_so_do, "loss": ve_loss, "metric": ve_metric, "cm": ve_cm, "kde": ve_kde, "tsne": ve_tsne}
    for ten in sys.argv[1:] or viec:
        print(ten)
        viec[ten]()

"""Xuất các hình của docs/report/Baocao.docx theo khổ in A4 (rộng tối đa 15,5 cm), chữ in ra từ khoảng 9 pt.

Giữ thiết kế của mã vẽ gốc (loại biểu đồ, màu, thang đo, nhãn, chú giải); chỉ tách hình ghép và tăng cỡ chữ.
Không huấn luyện, không chấm điểm lại, không lấy số liệu từ ảnh:
  - Hình 4.1       : gọi visualization.plot_training_history, lịch sử huấn luyện results_w11_GK_02
  - Hình 4.2–4.6   : cùng tham số vẽ với visualization.plot_baseline_metrics, five_seed_results.csv (GK_02)
  - Hình 4.7–4.11  : cùng tham số vẽ với week12/kde_loss_thuan_va_ket_hop.py, điểm thô cắt bỏ GK_01, lần chia 1
  - Hình 4.12–4.14 : cắt từng ô từ ảnh gốc của visualization.plot_ablation_tsne (tsne_goc_330dpi.png),
                     không chiếu lại t-SNE để vị trí các điểm giữ nguyên
Hình 3.1 là sơ đồ, vẽ lại theo bố cục ban đầu vì chỉ số trên quá nhỏ khi in. Hình 3.2 (hinh_3_2.png) là ảnh ban
đầu, chỉ cắt lề trắng nên không có mã vẽ ở đây.

Cách chạy (từ thư mục gốc repo):
    python src/python/plot_report_figures.py [tên nhóm: so_do loss metric cm kde tsne]
Ghi ra docs/report/figures/*.svg (vector; Hình 3.2, 4.2–4.4 và t-SNE chỉ có PNG) và *.png.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "report" / "figures"
W11 = ROOT / "docs" / "logs" / "week11" / "results" / "sv1_results"
GK01, GK02 = W11 / "results_w11_GK_01", W11 / "results_w11_GK_02"
CM = 1 / 2.54
sys.path[:0] = [str(ROOT / "src/python" / t) for t in ("week12", "week11", "")]
plt.rcParams["svg.fonttype"] = "path"
SO_DO = {"font.family": "Times New Roman", "mathtext.fontset": "stix"}   # sơ đồ
BIEU_DO = {"font.size": 10, "axes.titlesize": 11}                       # biểu đồ: phông mặc định như mã gốc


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


def _hop(ax, x, y, w, h, dau, dong=(), dam=False, fs=11, nen="#eaf1fa", buoc=0.50):
    mau = "white" if dam else "#12304f"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.15", lw=1.2,
                                ec="#12304f", fc="#1b3f66" if dam else nen, zorder=3))
    dau = [dau] if isinstance(dau, str) else dau
    n = len(dau) + len(dong)
    y0 = y + h / 2 + (n - 1) * buoc / 2
    for i, t in enumerate([*dau, *dong]):
        ax.text(x + w / 2, y0 - i * buoc, t, ha="center", va="center", color=mau, zorder=4,
                fontsize=fs if i < len(dau) else fs - 0.7, fontweight="bold" if i < len(dau) else "normal")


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
    plt.rcParams.update(SO_DO)
    # Hình 3.1: nét liền = suy diễn (phát hiện), nét đứt = huấn luyện. Tọa độ theo ảnh gốc 1800 x 1170.
    k = 15.5 / 1800
    fig, ax = _khung(15.5, 1170 * k)
    P = lambda *d: [(x * k, (1170 - y) * k) for x, y in d]
    t = lambda x, y, s, **kw: ax.text(*P((x, y))[0], s, **{"fontsize": 9.5, "color": "#12304f", "ha": "center", "va": "center", **kw})
    hop = lambda x0, y0, x1, y1, dau, dong, **kw: _hop(ax, x0 * k, (1170 - y1) * k, (x1 - x0) * k, (y1 - y0) * k, dau, dong,
                                                       **{"fs": 10.5, "buoc": 0.42, **kw})
    lien = lambda *d: _mui(ax, P(*d))
    dut = lambda *d, dau=True: _mui(ax, P(*d), net=True, dau=dau)
    ax.add_patch(FancyBboxPatch((240 * k, (1170 - 442) * k), 1130 * k, 300 * k, boxstyle="round,pad=0,rounding_size=0.2",
                                lw=1, ec="#7f9dbb", fc="#f6f9fd", zorder=1))
    t(805, 177, "Mã hóa và tái tạo", fontsize=11, fontweight="bold")
    hop(30, 232, 210, 390, "Yêu cầu", ["gốc x"])
    hop(262, 232, 472, 390, "Nhúng", ["ký tự"])
    hop(517, 232, 750, 390, "Mã hóa", ["CNN đa tỉ lệ"])
    hop(788, 210, 1095, 418, "Cổng ẩn", [r"$h = \mathrm{mean}(Z)$", r"$g = \sigma(W_g h + b_g)$", r"$\tilde{Z} = g \odot Z$"], dam=True)
    hop(1132, 232, 1357, 390, "Giải mã", ["logit ký tự"])
    hop(1402, 232, 1770, 390, "Đầu ra", ["Điểm s(x) so với T*", "thường / bất thường"])
    for a, b in ((210, 262), (472, 517), (750, 788), (1095, 1132), (1357, 1402)):
        lien((a, 312), (b, 312))
    lien((120, 232), (120, 67), (1582, 67), (1582, 232))
    t(855, 40, "Yêu cầu gốc dùng để tính điểm")
    t(180, 165, "suy"); t(180, 203, "diễn")
    # huấn luyện
    hop(255, 540, 640, 682, "Che bằng UNK", ["Hai phiên bản độc lập"])
    dut((120, 615), (255, 615))
    dut((427, 540), (427, 487), (367, 487), (367, 390))
    t(350, 500, r"$x^{(1)},\ x^{(2)}$", ha="right", fontsize=10.5)
    for y0, ten, ct in ((487, "Mất mát tái tạo", r"$L_{rec}(R(x^{(1)}),\ x)$"), (705, "Mất mát nhất quán", r"$L_{con}(\tilde{Z}^{(1)},\ \tilde{Z}^{(2)})$"),
                        (922, "Điều chuẩn cổng", r"$L_{sparse}(g^{(1)})$")):
        hop(1275, y0, 1725, y0 + 135, ten, [ct], buoc=0.5)
        dut((1725, y0 + 67), (1747, y0 + 67), dau=False)
    dut((1245, 390), (1245, 554), (1275, 554))
    t(1232, 487, r"$R(x^{(1)})$", ha="right", fontsize=10.5)
    dut((940, 418), (940, 772), (1275, 772))
    dut((940, 772), (940, 989), (1275, 989))
    t(1095, 735, r"$\tilde{Z}^{(1)},\ \tilde{Z}^{(2)}$", fontsize=10.5)
    t(1095, 955, r"$g^{(1)}$", fontsize=10.5)
    dut((1747, 554), (1747, 1080), (697, 1080), (697, 442))
    t(1200, 1106, "Lan truyền ngược mất mát có trọng số")
    dut((120, 390), (120, 1136), (1772, 1136), (1772, 450), (1500, 450), (1500, 487))
    t(487, 1110, "x làm mục tiêu tái tạo")
    luu(fig, "hinh_3_1")


# ------------------------------------------------------------------ RQ1
def ve_loss():
    import visualization as v
    hinh = []
    v._present_figure = lambda figure, **_: hinh.append(figure)
    v.plot_training_history(pd.read_csv(GK02 / "mslg_c3_benign_split_986923_seed_986923_history.csv"), 1, 986923, show=False)
    fig = hinh[0]                                    # hình đầu là Total Loss; tỷ lệ khung 8:5 như gốc
    fig.set_size_inches(12.7 * CM, 12.7 * CM * 5 / 8)
    fig.tight_layout()
    luu(fig, "hinh_4_01_mat_mat")
    plt.close("all")


MO_HINH = ["MSLG-CAE", "CNN-AE", "Isolation Forest", "One-Class SVM", "LOF", "LSTM-AE"]


def _test():
    d = pd.read_csv(GK02 / "five_seed_results.csv")
    d = d[d["Tập"] == "Test"]
    assert (d.groupby("Model").size() == 5).all()
    cot = ["Recall", "F1", "AUROC", "TN", "FP", "FN", "TP"]
    return d.groupby("Model", sort=False)[cot].agg(["mean", "std"]).reindex(MO_HINH)


def ve_metric():
    s = _test()
    mau = sns.color_palette("Blues", n_colors=len(MO_HINH) + 2)[2:]
    for so, m in enumerate(("Recall", "F1", "AUROC"), 2):
        fig, ax = plt.subplots(figsize=(13 * CM, 6.6 * CM))
        cot = ax.bar(MO_HINH, s[(m, "mean")], yerr=s[(m, "std")], capsize=4, color=mau, edgecolor="black", linewidth=1,
                     error_kw={"ecolor": "black", "elinewidth": 1.2, "capthick": 1.2})
        for c, h in zip(cot, ("", "//", "", "", "//", "")):
            c.set_hatch(h)
        ax.set(title=f"{m} (mean ± std)", ylabel="Giá trị", ylim=(0.85, 1.0), yticks=np.arange(0.85, 1.001, 0.05))
        ax.set_yticks(np.arange(0.85, 1.001, 0.01), minor=True)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.grid(axis="y", which="major", alpha=0.25)
        ax.grid(axis="y", which="minor", alpha=0.10, linewidth=0.5)
        fig.legend([cot[i] for i in (0, 3, 1, 4, 2, 5)], [MO_HINH[i] for i in (0, 3, 1, 4, 2, 5)], loc="lower center", ncol=3,
                   frameon=False, fontsize=10, handlelength=2.2, handleheight=1.0, columnspacing=1.4, borderaxespad=0.1)
        fig.tight_layout(rect=(0, 0.15, 1, 1), pad=0.4)
        # chỉ xuất PNG: Word làm vỡ nét gạch chéo của cột khi chuyển SVG sang PDF
        ten = f"hinh_4_{so:02d}_{m.lower()}"
        fig.savefig(OUT / f"{ten}.png", dpi=600)
        plt.close(fig)
        print("  ", ten)


def ve_cm():
    s = _test()
    for so, ten_hinh, nhom in ((5, "hoc_sau", ("MSLG-CAE", "CNN-AE", "LSTM-AE")), (6, "hoc_may", ("Isolation Forest", "One-Class SVM", "LOF"))):
        fig, axes = plt.subplots(1, 3, figsize=(15.5 * CM, 6.2 * CM))
        for ax, ten in zip(axes, nhom):
            o = ("TN", "FP", "FN", "TP")
            tb = np.array([s.loc[ten, (c, "mean")] for c in o])
            chu = np.array([f"{c}\n{s.loc[ten, (c, 'mean')]:.1f}\n± {s.loc[ten, (c, 'std')]:.1f}" for c in o])
            sns.heatmap(tb.reshape(2, 2), annot=chu.reshape(2, 2), fmt="", cmap="Blues", cbar=False, ax=ax,
                        xticklabels=("Benign", "Attack"), yticklabels=("Benign", "Attack"))
            ax.set(title=ten, xlabel="Dự đoán", ylabel="Thực tế")
        fig.tight_layout(pad=0.3, w_pad=0.8)
        luu(fig, f"hinh_4_{so:02d}_nham_lan_{ten_hinh}")


# ------------------------------------------------------------------ RQ3
def ve_kde():
    from kde_anomaly_score import MAU_ATTACK, MAU_BENIGN, MAU_PAYLOAD, co_payload_theo_id, mat_do
    from kde_loss_thuan_va_ket_hop import CAU_HINH, do_mot

    def hinh(ten, title, lop, t):
        fig, ax = plt.subplots(figsize=(15 * CM, 7.6 * CM))
        for luoi, f, mau, a, nhan in lop:
            ax.fill_between(luoi, f, color=mau, alpha=a, label=nhan)
        ax.axvline(t, color="#333", lw=1.2, ls="--", label="T* (FPR ≤ 10%)")
        ax.set_title(title, fontsize=10)
        ax.set_yticks([])
        ax.set_ylabel("Mật độ (Density)", fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=10, loc="upper right")
        ax.set_xlabel("anomaly score (chuẩn hoá theo benign Val, thang log có dấu)", fontsize=10)
        fig.tight_layout(pad=0.4)
        luu(fig, ten)

    for i, (ten, tep) in enumerate(CAU_HINH.items()):
        z = np.load(GK01 / f"raw_scores_ablation_split1_{tep}.npz")
        k, (vt, yt, t, luoi, fb, fa, _, _) = do_mot(z)
        so = f"AUROC {k['auroc_test']:.4f} · OVL {k['ovl_test']:.3f} · Recall {k['recall_tai_fpr10']:.3f}".replace(".", ",")
        hinh(f"hinh_4_{7 + i:02d}_kde_{i + 1}", f"{ten}\n{so}",
             [(luoi, fb, MAU_BENIGN, .35, "Benign"), (luoi, fa, MAU_ATTACK, .35, "Attack")], t)
        if i == 0:
            continue
        pay, i0 = np.zeros(len(yt), bool), np.flatnonzero(yt == 0)
        pay[i0] = co_payload_theo_id(z["test_ids"][i0], yt[i0])
        hinh(f"hinh_4_{9 + i:02d}_kde_nhom_{i}", ten,
             [(luoi, mat_do(vt[m], luoi), mau, .33, f"{nhom} (n = {format(int(m.sum()), ',').replace(',', '.')})")
              for nhom, m, mau in (("Normal, URL sạch", (yt == 0) & ~pay, MAU_BENIGN), ("Normal, URL có payload", (yt == 0) & pay, MAU_PAYLOAD),
                                   ("Attack", yt == 1, MAU_ATTACK))], t)


def ve_tsne():
    """Cắt từng ô và chú giải từ ảnh gốc 330 dpi; mỗi điểm ảnh giữ nguyên, không vẽ hay chiếu lại."""
    goc = Image.open(OUT / "tsne_goc_330dpi.png").convert("RGB")
    chu_giai = goc.crop((540, 70, 2020, 160))
    for so, o in enumerate(((30, 185, 1145, 1060), (1230, 185, 2345, 1060), (630, 1285, 1745, 2160)), 12):
        rong, cao = o[2] - o[0], o[3] - o[1]
        w = max(rong, chu_giai.width)
        anh = Image.new("RGB", (w, cao + chu_giai.height + 15), "white")
        anh.paste(chu_giai, ((w - chu_giai.width) // 2, 0))
        anh.paste(goc.crop(o), ((w - rong) // 2, chu_giai.height + 15))
        ten = f"hinh_4_{so:02d}_tsne_{so - 11}"
        anh.save(OUT / f"{ten}.png", dpi=(330, 330))
        print("  ", ten, anh.size)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    viec = {"so_do": ve_so_do, "loss": ve_loss, "metric": ve_metric, "cm": ve_cm, "kde": ve_kde, "tsne": ve_tsne}
    for ten in sys.argv[1:] or viec:
        print(ten)
        with plt.rc_context({} if ten == "so_do" else BIEU_DO):
            viec[ten]()

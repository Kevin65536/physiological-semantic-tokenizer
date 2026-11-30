"""G. Context representations and interventions on the frozen native reader."""

import numpy as np
import torch

from export_span_atlas import BRANCH, models
from span_atlas_views import COL, HB, PATH, T, fig, matrix, trace
from src.analysis.span_atlas import recurrence


def reader(d, page):
    z = d.context
    ev = d.reader_event
    p = np.load(d.folder / "context.npz")
    events = p["events"]
    ids = p["ids"][:, 2]
    states = p["states"][:, 2]
    keep = d.ma[events]
    es = events[keep]
    code = ids[keep]
    word = d.words[2]
    ei, t = np.where(code == word)
    event = es[ei]
    x = states[keep][ei, t]
    u, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
    coords = u[:, :2] * s[:2]
    f, ax = fig(1, 3)
    val = d.attr[1][event, 0, t, 1]
    im = ax[0].scatter(*coords.T, c=val, s=12, cmap="coolwarm")
    f.colorbar(im, ax=ax[0], label="HbO 斜率（相对 Hb/s）")
    ax[0].set(xlabel="状态 PC1", ylabel="状态 PC2", title=f"固定 Hb-S 词 {word}")
    for a, k in zip(ax[1:], (coords[:, 0].argmin(), coords[:, 0].argmax())):
        e = event[k]
        trace(
            a,
            d.wave(1, e=e, site=0).reshape(-1, 2),
            10,
            ["HbO", "HbR"],
            HB,
            start=-5,
            unit="相对 Hb",
            title=f"{d.people[e]} · PC1 {coords[k,0]:.1f}",
        )
        a.axvspan(T[t[k]], T[t[k]] + 2, alpha=0.2)
        ins = a.inset_axes([0, 0.85, 1, 0.12])
        ins.imshow(d.fam[e, :, 0], aspect="auto", cmap="tab10", vmin=0, vmax=9)
        ins.axis("off")
    page(
        "G1",
        "同一个 Hb 词在不同真实上下文中的表征",
        f"相同 Hb-S ID {word} 在全通道未遮蔽回放中有 {len(x)} 个心算 AF3Fp1 成员，来自 {len(set(d.people[event]))} 位开发被试。",
        f,
        "点是两秒词成员，颜色是同步实测斜率。右图选该词内部第一主成分的两个端点，阴影标出相同 ID；上方色带按四流固定行序排列。投影用于浏览。",
        "context.npz · 本位置全可见输出、事件发词表",
    )
    f, ax = fig(2, 3)
    for a, key, title in zip(
        ax[:4],
        ("book", "time", "space", "final"),
        ("完整词向量", "掩码后的时间状态", "加入同模态交换", "加入跨模态并归一化"),
    ):
        matrix(a, recurrence(z["2" + key]), title, "同一事件格号", "同一事件格号", cmap="magma")
    h = d.wave(1, e=ev, site=0).reshape(-1, 2)
    trace(ax[4], h, 10, ["HbO", "HbR"], HB, start=-5, unit="相对 Hb")
    attr = d.attr[1][ev, 0, :, 1:]
    matrix(ax[5], recurrence(attr), "实测双斜率距离", "格号", "格号")
    page(
        "G2",
        "掩码前的词和三次实际处理后的距离结构",
        "同一事件、同一 Hb-S 位置按时间排序；模型在第 5–10 格（从零编号）隐藏全部 Hb 位置。",
        f,
        "第一幅为完整输入的静态词向量。其余依次是掩码输入的时间 Transformer、加空间消息的状态、加跨模态消息并层归一化后的状态。颜色为各表示每维 RMS 距离，独立色标。",
        d.meta.id[ev],
    )
    b = 2
    slot = 7
    pred = z["2top"][slot]
    prob = z["2prob"][slot]
    true = z["2true"][slot]
    net = models(17, "cpu")[0][1]
    f, ax = fig(2, 3)
    ax[0].bar(range(5), prob, color=COL[0])
    ax[0].set(
        xticks=range(5),
        xticklabels=pred,
        title=f"隐藏真词 {true}（族 {d.maps[2][true]}）",
        ylabel="完整词表 softmax 概率",
        xlabel="候选 ID",
    )
    for i, (a, w) in enumerate(zip(ax[1:], pred)):
        from src.foundation.typed_span import view_codes

        with torch.inference_mode():
            _, visible_ids = view_codes(net, torch.tensor(z["shown1"])[None, None])
        streams = [
            np.where(z[f"{k}mask"], z[f"{k}top"][:, 0], visible_ids[j][0, 0].numpy())
            for j, k in enumerate((2, 3))
        ]
        streams[0][slot] = w
        with torch.inference_mode():
            out = net.decode_ids({branch: torch.tensor(v)[None].long() for branch, v in zip("SO", streams)})
        predh = out["S"][0, slot].numpy().reshape(-1, 2) * d.scale[ev, 1, 0]
        trace(
            a,
            predh,
            10,
            ["解码 S-HbO", "解码 S-HbR"],
            HB,
            unit="相对 Hb",
            title=f"ID {w} · 族 {d.maps[2][w]}",
        )
        e, t0 = np.where(d.ids[d.tr, 2, 0] == w)
        if len(e):
            ref = d.data[1, "x"][d.tr[e[0]], 0, t0[0]].reshape(-1, 2) * d.scale[d.tr[e[0]], 1, 0]
            a.plot(np.arange(20) / 10, ref[:, 0], ":", color="black", label="实测 HbO")
            a.legend(fontsize=6)
    page(
        "G3",
        "隐藏位置的候选词、概率与生理词族",
        f"本隐藏格真实 Hb-S ID 为 {true}，前五个候选总概率为 {prob.sum():.2%}，覆盖 {len(set(d.maps[2][pred]))} 个词族。",
        f,
        "候选来自完整 1,024 词表。逐次只替换当前 Hb-S 格，保持其余完成序列和 Hb-O 固定，再作整数解码；黑虚线给有心算训练成员时的首个实测 HbO。",
        d.meta.id[ev],
    )
    f, ax = fig(2, 2)
    for m in range(2):
        scale = d.scale[ev, m, 0]
        rate = (200, 10)[m]
        wave = z[f"wave{m}"].reshape(-1, 1 + m) * scale
        pred = z[f"completion{m}"].reshape(-1, 1 + m) * scale
        shown = z[f"shown{m}"].reshape(-1, 1 + m) * scale
        a = ax[m * 2]
        trace(
            a,
            np.c_[wave[:, 0], pred[:, 0], shown[:, 0]],
            rate,
            ["真实目标", "整数解码", "可见输入"],
            start=-5,
            title=("EEG", "HbO")[m],
            unit=("µV", "相对 Hb")[m],
        )
        mask = z[f"{2*m}mask"]
        a.axvspan(T[mask][0], T[mask][-1] + 2, alpha=0.13)
        a = ax[m * 2 + 1]
        a.plot(T, z[f"{2*m}true"], "o-", label="真实 S 词")
        a.plot(T[mask], z[f"{2*m}top"][mask, 0], "s--", label="隐藏格首选")
        a.legend()
        a.set(xlabel="相对事件 (s)", ylabel="精确 ID（类别）")
    err = [
        np.sqrt(np.mean((z[f"wave{m}"][z[f"{2*m}mask"]] - z[f"completion{m}"][z[f"{2*m}mask"]]) ** 2))
        * d.scale[ev, m, 0]
        for m in range(2)
    ]
    page(
        "G4",
        "完整掩码片段的真实轨迹与补全",
        f"示例的隐藏区 EEG 和双颜色 Hb 波形 RMSE 分别为 {err[0]:.2f} µV 与 {err[1]:.4g} 相对 Hb，分别评分 3 格与 6 格。",
        f,
        "目标模态所有站点同时遮蔽，遮蔽先于 tokenizer 和 Hb 参考计算。可见部分使用掩码输入发词，隐藏部分使用两分支各自的最高概率词，再解码整窗。",
        d.meta.id[ev],
    )
    f, ax = fig(2, 4)
    gates = []
    for path in range(4):
        a, b = divmod(path, 2)
        key = f"{2+b}{a}"
        w = z[key + "weights"][:, :-1].reshape(15, -1, 15)
        matrix(ax[path], w.sum(1), PATH[path] + " 实际概率", "EEG 源格", "Hb 查询格", vmin=0, vmax=1)
        y = z[key + "message_norm"]
        null = z[key + "weights"][:, -1]
        gate = float(z[key + "gate"])
        gates.append(gate)
        axis = ax[4 + path]
        axis.plot(T, y, "-", label="消息范数")
        axis.plot(T, null, ":", label="空键概率")
        axis.set(
            title=f"gate {gate:.3f} · |V|均值 {z[key+'value_norm'].mean():.2f}", xlabel="相对事件时间 (s)"
        )
        axis.legend(fontsize=7)
    page(
        "G5",
        "四条路径的注意力、门控和实际消息",
        "对同一 Hb 查询位置，SS、SO、OS、OO 四个已学 gate 依次为 "
        + "、".join(f"{g:.3f}" for g in gates)
        + "。",
        f,
        "上排把实际允许的邻居键按源时间求和；概率还保留一个零值空键。下方为 gate 乘加权 value 后的向量范数和空键概率，标题给 value 范数均值。对应实测 EEG/Hb 见 G4。",
        d.meta.id[ev],
    )
    f, ax = fig(4, 4)
    for path in range(4):
        a, b = divmod(path, 2)
        pre = f"{2+b}{a}"
        for j, (key, name) in enumerate(
            (("allowed", "连接支持"), ("kernel", "无内容核"), ("weights", "实际"), ("shift", "源词移两格"))
        ):
            v = z[pre + key]
            v = v if key == "allowed" else v[:, :-1]
            arr = v.reshape(15, -1, 15)
            ax[path * 4 + j].imshow(
                arr.any(1) if key == "allowed" else arr.sum(1),
                aspect="auto",
                vmin=0,
                vmax=1,
                cmap="viridis",
                interpolation="nearest",
            )
            ax[path * 4 + j].set(title=f"{PATH[path]} · {name}", xticks=[0, 7, 14], yticks=[0, 7, 14])
    page(
        "G6",
        "将数据内容与时间先验、连接范围分开检查",
        "行是从 EEG 到 Hb 的四条分支路径。列依次为允许连接、仅位置核、实际注意力、固定位置后循环平移源词四秒的注意力。",
        f,
        "横轴源格、纵轴目标格，格长两秒。支持是 0/1，其余统一为 0 至 1 的概率（紫低黄高），对空间邻居求和，保留空键分母。SS 的显式基准时间先验中心为 Hb 晚四秒。",
        d.meta.id[ev],
    )
    f, ax = fig(2, 3)
    for row, m in enumerate((1, 0)):
        key = str(2 * m)
        v = z[key + "src_valid"]
        vt = z[key + "valid"]
        fam = d.maps[2 * m]
        delta = (fam[z[key + "near_id"]] != fam[z[key + "base_id"]]).astype(float)
        for col, (arr, ok, title) in enumerate(
            (
                (z[key + "source_id_delta"], v, "源 S 词改变"),
                (z[key + "state_delta"], vt, "目标状态变化范数"),
                (delta, vt, "目标首选 S 族改变"),
            )
        ):
            matrix(
                ax[row * 3 + col],
                np.where(ok, arr, np.nan),
                ("EEG→Hb", "Hb→EEG")[row] + " · " + title,
                "两秒格",
                "原生位置",
            )
    page(
        "G7",
        "局部幅度替换后的实际时间与空间支持",
        "只把一个原生源位置第 6 格（事件相对 +7 至 +9 秒）的原始输入乘 0.95，然后重新计算 tokenizer、上下文及预测。",
        f,
        "目标遮蔽和其他输入固定。左列是源精确 ID 变化，中列是连续目标状态欧氏差，右列是输出首选词族变化；无效格留白。可连接范围见 G6，同一矩阵中的相邻格共享窗口。",
        d.meta.id[ev],
    )
    f, ax = fig(2, 2)
    changed = []
    for j, m in enumerate((0, 1)):
        b = 2 * m
        k = str(b)
        before = d.maps[b][z[k + "top"][:, 0]]
        after = d.maps[b][z[k + "swap_id"]]
        changed.append(int(np.sum((before != after) & z[k + "mask"])))
        ax[2 * j].plot(T, before, "o-", label="原模型")
        ax[2 * j].plot(T, after, "s--", label="交换后")
        ax[2 * j].legend()
        ax[2 * j].set(title=BRANCH[b] + " 补全首选族", xlabel="事件时间 (s)", ylabel="族号")
        diff = np.linalg.norm(z[k + "swap_state"] - z[k + "final"], axis=-1)
        ax[2 * j + 1].plot(T, diff)
        ax[2 * j + 1].set(ylabel="状态差的欧氏范数", xlabel="事件时间 (s)", title="交换真实源片段后")
        for a in ax[2 * j : 2 * j + 2]:
            a.axvspan(T[z[k + "mask"]][0], T[z[k + "mask"]][-1] + 2, alpha=0.12)
    page(
        "G8",
        "交换实测源片段后模型如何改变补全",
        f"交换一个源位置相邻的两个实测两秒片段后，目标 EEG-S 的 3 个隐藏格有 {changed[0]} 格改变首选族，Hb-S 的 6 个隐藏格有 {changed[1]} 格改变。",
        f,
        "交换第 5、6 格，固定另一模态与掩码，从原始输入重新编码。阴影标出目标隐藏段；同时检查连续状态和离散首选族，结果描述冻结模型对顺序替换的响应。",
        d.meta.id[ev],
    )

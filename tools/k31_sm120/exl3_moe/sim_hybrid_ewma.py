#!/usr/bin/env python3
"""CPU-only OOS CV simulator comparing MXFP4 EWMA, M3d static, M3d+PCIE_SPLIT, and Hybrid EXL3+dyn EWMA MXFP4."""
import base64
import io
import json
from pathlib import Path
import numpy as np

rdir = Path("/routes")
odd_files = sorted([p for p in rdir.glob("seq_*.json") if int(p.stem.split("_")[1]) % 2 == 1])
print(f"Loaded {len(odd_files)} strictly OOS odd sequences: {[p.name for p in odd_files]}", flush=True)

seqs = []
for p in odd_files:
    obj = json.loads(p.read_text())
    pt = int(obj["usage"]["prompt_tokens"])
    raw = base64.b64decode(obj["choices"][0]["routed_experts"])
    arr = np.load(io.BytesIO(raw))
    if arr.shape[1] == 93:
        arr = arr[:, 1:, :]
    seqs.append((p.name, pt, arr))
print(f"Total OOS decode tokens across {len(seqs)} seqs: {sum(max(0, a.shape[0]-pt) for _, pt, a in seqs)}", flush=True)

pl_m3d = json.loads(Path("/pl/placement_m3d_573.json").read_text())["layers"]

B_K4 = 2088192
B_K3 = 1572096
B_MX = 2193408
PTAB = 92 * (9 * 896 * 8 + 2 * 896)
E = 896
L = 92


def make_exl3_plan(cap_gib_exl3):
    k4_tot = L * 64
    k3_lists = [pl_m3d[str(l + 1)]["resident"][64:] for l in range(L)]
    k4_lists = [pl_m3d[str(l + 1)]["resident"][:64] for l in range(L)]
    k3_bytes = sum(len(x) for x in k3_lists) * B_K3
    avail = max(0, int(cap_gib_exl3 * 1024**3) - k4_tot * B_K4 - PTAB)
    frac = min(1.0, avail / max(k3_bytes, 1))
    res = []
    tot_exl3 = 0
    for l in range(L):
        n_k3 = int(len(k3_lists[l]) * frac)
        n_tot = max(64, ((64 + n_k3) // 16) * 16)
        r = k4_lists[l] + k3_lists[l][: max(0, n_tot - 64)]
        res.append(r)
        tot_exl3 += len(r)
    gib = (k4_tot * B_K4 + (tot_exl3 - k4_tot) * B_K3 + PTAB) / 1024**3
    return res, gib


def sim_policy(
    name,
    static_lists,
    dyn_slots_per_layer,
    use_ewma=True,
    prefill_warm=True,
    decay=0.97,
    hyst=1.8,
    cooldown=2,
    max_promo=3,
    verify_T=3,
    use_pcie_split=True,
):
    static_sets = [set(s) for s in static_lists]
    dyn_mask = np.zeros((L, E), dtype=np.bool_)
    static_mask = np.zeros((L, E), dtype=np.bool_)
    for l in range(L):
        for e in static_sets[l]:
            static_mask[l, e] = True
        if dyn_slots_per_layer > 0:
            st = static_sets[l]
            cand = [e for e in pl_m3d[str(l + 1)]["resident"] if e not in st]
            if len(cand) < dyn_slots_per_layer:
                cand += [e for e in range(E) if e not in st and e not in cand]
            for e in cand[:dyn_slots_per_layer]:
                dyn_mask[l, e] = True

    scores = np.zeros((L, E), dtype=np.float32)
    last_promo = np.full((L, E), -1000, dtype=np.int32)
    step = 0
    tot_pairs = 0
    miss_pairs = 0
    tot_layers_run = 0
    tot_miss_exp = 0
    tot_cpu_exp_after_split = 0
    tot_dyn_hits = 0

    for _, pt, arr in seqs:
        T_all = arr.shape[0]
        p_end = min(pt, T_all)
        if prefill_warm and dyn_slots_per_layer > 0 and p_end > 0:
            pf = arr[:p_end]
            for l in range(L):
                cnts = np.bincount(pf[:, l, :].ravel(), minlength=E)
                cnts[static_mask[l]] = 0
                cur_dyn = np.nonzero(dyn_mask[l])[0]
                non_res = np.nonzero((~static_mask[l]) & (~dyn_mask[l]) & (cnts > 0))[0]
                if len(non_res) == 0:
                    continue
                order_in = non_res[np.argsort(-cnts[non_res])]
                order_out = cur_dyn[np.argsort(cnts[cur_dyn])]
                for ei, eo in zip(order_in, order_out):
                    if cnts[ei] > cnts[eo]:
                        dyn_mask[l, eo] = False
                        dyn_mask[l, ei] = True
                        scores[l, ei] = max(scores[l, ei], float(cnts[ei]) * 0.25)
                    else:
                        break
        dec = arr[p_end:]
        for t0 in range(0, len(dec), verify_T):
            chunk = dec[t0 : t0 + verify_T]
            if len(chunk) == 0:
                break
            step += 1
            for l in range(L):
                ids = chunk[:, l, :].ravel()
                tot_pairs += len(ids)
                in_st = static_mask[l, ids]
                in_dy = dyn_mask[l, ids]
                tot_dyn_hits += int(in_dy.sum())
                miss_m = (~in_st) & (~in_dy)
                n_mp = int(miss_m.sum())
                miss_pairs += n_mp
                tot_layers_run += 1
                uniq_m = np.unique(ids[miss_m]) if n_mp > 0 else np.empty(0, dtype=np.int32)
                n_me = len(uniq_m)
                tot_miss_exp += n_me
                if use_pcie_split and n_me >= 4:
                    pcie_take = min(6, max(1, (n_me * 2) // 7))
                    tot_cpu_exp_after_split += n_me - pcie_take
                else:
                    tot_cpu_exp_after_split += n_me

                if use_ewma and dyn_slots_per_layer > 0:
                    scores[l] *= decay
                    uniq_all, cnt_all = np.unique(ids, return_counts=True)
                    scores[l, uniq_all] += cnt_all
                    if n_me > 0:
                        cur_dyn = np.nonzero(dyn_mask[l])[0]
                        cand_v = [e for e in cur_dyn if (step - last_promo[l, e]) >= cooldown]
                        if cand_v:
                            cand_v.sort(key=lambda e: scores[l, e])
                            m_sorted = sorted(uniq_m.tolist(), key=lambda e: -scores[l, e])
                            p_cnt = 0
                            vi = 0
                            for em in m_sorted:
                                if p_cnt >= max_promo or vi >= len(cand_v):
                                    break
                                ev = cand_v[vi]
                                if scores[l, em] > scores[l, ev] * hyst:
                                    dyn_mask[l, ev] = False
                                    dyn_mask[l, em] = True
                                    last_promo[l, em] = step
                                    p_cnt += 1
                                    vi += 1
    hit = 100.0 * (1.0 - miss_pairs / max(tot_pairs, 1))
    dyn_share = 100.0 * (tot_dyn_hits / max(tot_pairs, 1))
    me_per_l = tot_miss_exp / max(tot_layers_run, 1)
    cpu_per_l = tot_cpu_exp_after_split / max(tot_layers_run, 1)
    est_cpu_ms = cpu_per_l * 32.0 * 92 / 1000.0
    print(
        f"{name:44s} | hit={hit:5.2f}% (dyn={dyn_share:4.1f}%) | "
        f"miss/L={me_per_l:4.2f} -> cpu/L={cpu_per_l:4.2f} | est_cpu={est_cpu_ms:5.1f}ms",
        flush=True,
    )


for verify_T in (3, 7):
    print(f"\n=== OOS CV Simulation (verify T={verify_T}, Total MoE VRAM <= 66.8 GiB = FULL 524K KV + 4608 batch) ===", flush=True)
    sim_policy("MXFP4 352 dyn EWMA (66.1G, +split)", [[] for _ in range(L)], 352, True, True, verify_T=verify_T, use_pcie_split=True)
    s475, g475 = make_exl3_plan(68.0)
    sim_policy(f"M3d static {sum(len(x) for x in s475)/L:.0f} ({g475:.1f}G, NO split)", s475, 0, False, False, verify_T=verify_T, use_pcie_split=False)
    sim_policy(f"M3d static {sum(len(x) for x in s475)/L:.0f} ({g475:.1f}G, +PCIE_SPLIT)", s475, 0, False, False, verify_T=verify_T, use_pcie_split=True)
    for dyn in (16, 32, 48, 64, 96, 128):
        dyn_gib = dyn * L * B_MX / 1024**3
        exl3_cap = 66.8 - dyn_gib + 0.9
        s_exl, g_exl = make_exl3_plan(exl3_cap)
        tot_g = g_exl + dyn_gib
        avg_e = sum(len(x) for x in s_exl) / L
        sim_policy(
            f"HYBRID {avg_e:.0f} EXL3 + {dyn:3d} dyn MX ({tot_g:.1f}G,+sp)",
            s_exl, dyn, True, True, verify_T=verify_T, use_pcie_split=True,
        )

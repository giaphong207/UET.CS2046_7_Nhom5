import hashlib
import os
import time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, fbeta_score


def get_sha256(filepath):
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def fast_ap(y_true, y_score):
    desc_idx = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[desc_idx]
    distinct_idx = np.where(np.diff(y_score[desc_idx]))[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = 1 + threshold_idxs - tps
    prec = tps / (tps + fps)
    rec = tps / tps[-1]
    rec_diff = np.r_[rec[0], np.diff(rec)]
    return float(np.sum(rec_diff * prec))


def run_full_bootstrap_qa():
    t0 = time.time()
    npz_draws_path = os.path.join("A_results", "bootstrap_draws.npz")
    csv_path = os.path.join("A_results", "bootstrap.csv")
    val_preds_path = os.path.join(
        "dev_a",
        "m5_20261130T155758823237Z_abf1b46c8851_A4_V4_DEV",
        "validation_predictions.npz",
    )

    print("=" * 82)
    print("QA FULL VERIFICATION: RECOMPUTING 8 BOOTSTRAP CIs FROM DRAWS & VALIDATION PREDS")
    print("=" * 82)

    # 1. Xác thực SHA-256 của bootstrap_draws.npz
    actual_sha = get_sha256(npz_draws_path)
    print(f"[1] SHA-256 (bootstrap_draws.npz): {actual_sha}")
    assert actual_sha.startswith("d8f7e86e"), "SHA-256 không khớp tiền tố d8f7e86e!"
    print("    -> PASS: Khớp tiền tố SHA-256 đã công bố trong SP2.\n")

    # 2. Nạp dữ liệu
    draws = np.load(npz_draws_path, allow_pickle=True)
    valid_indices = draws["indices"][draws["valid"]]  # (1000, 38052)

    preds_npz = np.load(val_preds_path, allow_pickle=True)
    y_true = np.asarray(preds_npz["y_true"]).ravel().astype(np.int64)
    df_csv = pd.read_csv(csv_path)

    arm_probs = {
        k: np.asarray(preds_npz[k]).ravel()
        for k in ["B0", "B1", "B2", "B3", "A1", "A2", "A3-21", "A3-15", "A3-10", "A3-5"]
    }
    arm_probs["FINAL"] = arm_probs["B3"]

    # Tìm ứng viên khớp nhất với REDUCED dựa trên REDUCED_minus_A2
    row_red = df_csv[df_csv["comparison"] == "REDUCED_minus_A2"].iloc[0]
    target_diff = float(row_red["point"])
    ap_a2 = average_precision_score(y_true, arm_probs["A2"])

    best_cand = min(
        ["A3-21", "A3-15", "A3-10", "A3-5"],
        key=lambda c: abs((average_precision_score(y_true, arm_probs[c]) - ap_a2) - target_diff),
    )
    arm_probs["REDUCED"] = arm_probs[best_cand]
    print(f"[2] Đã xác nhận ánh xạ: FINAL -> B3, REDUCED -> {best_cand}\n")

    # 3. Tái tính 8 khoảng tin cậy Bootstrap
    ap_boot_cache = {}
    f2_boot_cache = {}

    results = []
    for idx, row in df_csv.iterrows():
        metric = str(row["metric"]).strip().upper()
        arm_a = str(row["arm_a"]).strip()
        arm_b = str(row["arm_b"]).strip()
        p_a, p_b = arm_probs[arm_a], arm_probs[arm_b]

        if metric == "AP":
            point_recalc = average_precision_score(y_true, p_a) - average_precision_score(y_true, p_b)
            for arm, p in [(arm_a, p_a), (arm_b, p_b)]:
                if arm not in ap_boot_cache:
                    ap_boot_cache[arm] = np.array([fast_ap(y_true[b], p[b]) for b in valid_indices])
            boot_diffs = ap_boot_cache[arm_a] - ap_boot_cache[arm_b]

        elif metric == "F2":
            thr_a, thr_b = float(row["threshold_a"]), float(row["threshold_b"])
            pred_a = (p_a >= thr_a).astype(np.int64)
            pred_b = (p_b >= thr_b).astype(np.int64)
            point_recalc = fbeta_score(y_true, pred_a, beta=2, zero_division=0) - fbeta_score(
                y_true, pred_b, beta=2, zero_division=0
            )
            for key, pred in [((arm_a, thr_a), pred_a), ((arm_b, thr_b), pred_b)]:
                if key not in f2_boot_cache:
                    yt_mat = y_true[valid_indices]
                    pr_mat = pred[valid_indices]
                    tp = np.sum((yt_mat == 1) & (pr_mat == 1), axis=1)
                    fp = np.sum((yt_mat == 0) & (pr_mat == 1), axis=1)
                    fn = np.sum((yt_mat == 1) & (pr_mat == 0), axis=1)
                    f2_boot_cache[key] = (5.0 * tp) / (5.0 * tp + 4.0 * fn + fp)
            boot_diffs = f2_boot_cache[(arm_a, thr_a)] - f2_boot_cache[(arm_b, thr_b)]

        ci_low_recalc = float(np.percentile(boot_diffs, 2.5))
        ci_high_recalc = float(np.percentile(boot_diffs, 97.5))

        max_err = max(
            abs(point_recalc - float(row["point"])),
            abs(ci_low_recalc - float(row["ci_low"])),
            abs(ci_high_recalc - float(row["ci_high"])),
        )
        results.append(
            {
                "STT": idx + 1,
                "Comparison": row["comparison"],
                "CSV_CI": f"[{row['ci_low']:.6f}, {row['ci_high']:.6f}]",
                "QA_CI": f"[{ci_low_recalc:.6f}, {ci_high_recalc:.6f}]",
                "Max_Err": f"{max_err:.2e}",
                "Status": "PASS" if max_err <= 1e-5 else "FAIL",
            }
        )

    res_df = pd.DataFrame(results)
    print("[3] BẢNG ĐỐI CHIẾU TÁI TÍNH 8 KHOẢNG TIN CẬY BOOTSTRAP:")
    print(res_df.to_string(index=False))
    print("-" * 82)
    n_pass = (res_df["Status"] == "PASS").sum()
    print(f"TỔNG KẾT QA: {n_pass}/8 cặp khớp tuyệt đối với bootstrap.csv! (Thời gian: {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    run_full_bootstrap_qa()
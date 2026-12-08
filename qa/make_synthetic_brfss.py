#!/usr/bin/env python3
"""make_synthetic_brfss.py - tao CSV TONG HOP cung schema BRFSS 2015 (253.680 dong) de DIEN TAP.

DU LIEU GIA. Khong dung de bao cao ket qua. Muc dich: chay thu A4 --demo -> A5 -> qa_a_run.py
tren Kaggle de do thoi gian, bo nho, kiem tra moi truong va luong chay truoc khi A chay that.
Ten file mac dinh KHAC ten file chinh thuc de khong nham.

    python make_synthetic_brfss.py --out synthetic_brfss_253680.csv
"""
import argparse
import hashlib
import numpy as np
import pandas as pd

COLUMNS = ['Diabetes_binary', 'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke',
           'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies', 'HvyAlcoholConsump',
           'AnyHealthcare', 'NoDocbcCost', 'GenHlth', 'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex',
           'Age', 'Education', 'Income']


def make(rows, seed, prevalence):
    r = np.random.default_rng(seed)
    age = np.clip(np.round(r.normal(8, 3, rows)), 1, 13)
    sex = r.integers(0, 2, rows)
    income = np.clip(np.round(r.normal(5.5, 2, rows)), 1, 8)
    edu = np.clip(np.round(r.normal(4.8, 1.0, rows)), 1, 6)
    bmi = np.clip(np.round(r.normal(25, 4, rows) + 0.4 * (age - 8) + r.normal(0, 3, rows)), 12, 90)
    sig = lambda z: 1 / (1 + np.exp(-z))
    highbp = (r.random(rows) < sig(-0.6 + 0.35 * (age - 8) + 0.08 * (bmi - 28))).astype(float)
    highchol = (r.random(rows) < sig(-0.7 + 0.25 * (age - 8) + 0.05 * (bmi - 28))).astype(float)
    genh = np.clip(np.round(2.6 + 0.12 * (age - 8) + 0.06 * (bmi - 28) - 0.15 * (income - 5.5) + r.normal(0, 0.9, rows)), 1, 5)
    diffwalk = (r.random(rows) < sig(-2.0 + 0.5 * (genh - 3) + 0.1 * (age - 8))).astype(float)
    heart = (r.random(rows) < sig(-2.8 + 0.3 * (age - 8) + 0.6 * highbp)).astype(float)
    stroke = (r.random(rows) < sig(-3.6 + 0.2 * (age - 8) + 0.5 * highbp)).astype(float)
    phys = np.where(r.random(rows) < sig(-1.0 + 0.5 * (genh - 3)), np.round(r.exponential(8, rows)), 0)
    ment = np.where(r.random(rows) < 0.25, np.round(r.exponential(7, rows)), 0)
    data = dict(
        HighBP=highbp, HighChol=highchol, CholCheck=(r.random(rows) < 0.96).astype(float), BMI=bmi,
        Smoker=(r.random(rows) < 0.44).astype(float), Stroke=stroke, HeartDiseaseorAttack=heart,
        PhysActivity=(r.random(rows) < 0.76).astype(float), Fruits=(r.random(rows) < 0.63).astype(float),
        Veggies=(r.random(rows) < 0.81).astype(float), HvyAlcoholConsump=(r.random(rows) < 0.06).astype(float),
        AnyHealthcare=(r.random(rows) < 0.95).astype(float), NoDocbcCost=(r.random(rows) < 0.09).astype(float),
        GenHlth=genh, MentHlth=np.clip(ment, 0, 30), PhysHlth=np.clip(phys, 0, 30), DiffWalk=diffwalk,
        Sex=sex.astype(float), Age=age, Education=edu, Income=income)
    z = (0.9 * highbp + 0.5 * highchol + 0.045 * (bmi - 28) + 0.45 * (genh - 3) + 0.22 * (age - 8)
         + 0.4 * heart + 0.3 * diffwalk - 0.1 * (income - 5.5) + 0.2 * sex)
    lo, hi = -12.0, 4.0
    for _ in range(60):  # tim he so chan de dat dung ty le duong
        mid = (lo + hi) / 2
        if sig(z + mid).mean() > prevalence:
            hi = mid
        else:
            lo = mid
    y = (r.random(rows) < sig(z + (lo + hi) / 2)).astype(float)
    df = pd.DataFrame(data)
    df.insert(0, 'Diabetes_binary', y)
    return df[COLUMNS]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='synthetic_brfss_253680.csv')
    ap.add_argument('--rows', type=int, default=253680)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--prevalence', type=float, default=0.1393)
    a = ap.parse_args()
    df = make(a.rows, a.seed, a.prevalence)
    df.to_csv(a.out, index=False)
    digest = hashlib.sha256(open(a.out, 'rb').read()).hexdigest()
    print('Da ghi %s: %d dong, ty le duong %.4f' % (a.out, len(df), df.Diabetes_binary.mean()))
    print('SHA-256: ' + digest)
    print('*** DU LIEU GIA - chi de dien tap, khong dung lam ket qua bao cao ***')


if __name__ == '__main__':
    main()
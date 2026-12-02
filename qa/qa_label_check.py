#!/usr/bin/env python3
"""qa_label_check.py - D: xac minh nghia nhan Diabetes_binary bang crosstab hai file CSV goc.

    python qa_label_check.py --binary diabetes_binary_health_indicators_BRFSS2015.csv \
                             --three diabetes_012_health_indicators_BRFSS2015.csv

Kiem: hai file cung so dong; MOI cot dac trung giong het nhau tung dong; bang cheo
Diabetes_012 x Diabetes_binary. Ket luan nhan duong = chi lop 2 (dai thao duong) hay gom ca lop 1.
Khong kiem duoc (can doc tai lieu tac gia Kaggle): file 3 lop ghi lop 1 la tien dai thao duong.
"""
import argparse
import sys
import pandas as pd


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--binary', required=True)
    ap.add_argument('--three', required=True)
    a = ap.parse_args()
    b, t = pd.read_csv(a.binary), pd.read_csv(a.three)
    ok = True
    print('So dong: binary=%d, 3-class=%d -> %s' % (len(b), len(t), 'PASS' if len(b) == len(t) else 'FAIL'))
    ok &= len(b) == len(t)
    fb = [c for c in b.columns if c != 'Diabetes_binary']
    ft = [c for c in t.columns if c != 'Diabetes_012']
    same_cols = fb == ft
    print('Cung danh sach/thu tu cot dac trung: %s' % ('PASS' if same_cols else 'FAIL'))
    ok &= same_cols
    if same_cols and len(b) == len(t):
        diff = int((b[fb].to_numpy() != t[ft].to_numpy()).any(axis=1).sum())
        print('So dong co dac trung KHAC nhau giua hai file: %d -> %s' % (diff, 'PASS' if diff == 0 else 'FAIL (khong the ghep theo vi tri)'))
        ok &= diff == 0
        ct = pd.crosstab(t['Diabetes_012'], b['Diabetes_binary'])
        print('\nBang cheo (hang = Diabetes_012, cot = Diabetes_binary):')
        print(ct.to_string())
        pos_classes = [int(c) for c in ct.index if ct.loc[c].get(1, 0) > 0]
        neg_only = [int(c) for c in ct.index if ct.loc[c].get(1, 0) == 0]
        print('\nCac lop 3-class co nhan binary = 1: %s; chi co binary = 0: %s' % (pos_classes, neg_only))
        if pos_classes == [2] and 1 in neg_only:
            print('KET LUAN: Diabetes_binary = 1 CHI gom lop 2 (dai thao duong); lop 1 (tien dai thao duong) nam trong nhan 0.')
            print('-> Cach ghi "gop tien dai thao duong va dai thao duong" la SAI voi du lieu. Sua tai lieu (de cuong, QA audit, kickoff, SP1/SP2).')
        elif 1 in pos_classes and 2 in pos_classes:
            print('KET LUAN: nhan 1 gom ca lop 1 va lop 2 (tien dai thao duong + dai thao duong).')
        else:
            print('KET LUAN: cau truc khac du kien, can xem bang cheo.')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
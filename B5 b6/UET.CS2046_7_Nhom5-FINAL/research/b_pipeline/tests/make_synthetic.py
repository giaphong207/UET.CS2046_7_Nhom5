"""Sinh dữ liệu GIẢ (cùng schema BRFSS) để smoke test luồng chạy. Số liệu không có ý nghĩa khoa học."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
rng = np.random.default_rng(0)
cols = ["HighBP","HighChol","CholCheck","BMI","Smoker","Stroke","HeartDiseaseorAttack","PhysActivity",
        "Fruits","Veggies","HvyAlcoholConsump","AnyHealthcare","NoDocbcCost","GenHlth","MentHlth",
        "PhysHlth","DiffWalk","Sex","Age","Education","Income"]
rngs = {"BMI": (15, 50), "GenHlth": (1, 6), "MentHlth": (0, 31), "PhysHlth": (0, 31),
        "Age": (1, 14), "Education": (1, 7), "Income": (1, 9)}
df = pd.DataFrame({c: rng.integers(*rngs.get(c, (0, 2)), n) for c in cols})
z = 0.04*df.BMI + 0.3*df.GenHlth + 0.15*df.Age + 0.8*df.HighBP + rng.normal(0, 1, n)
df.insert(0, "Diabetes_binary", (z > np.quantile(z, 0.86)).astype(float))
df.to_csv(out / "diabetes_binary_health_indicators_BRFSS2015.csv", index=False)
# file 3 lop thang hang voi file nhi phan theo S9: Diabetes_012 == 2 <=> Diabetes_binary == 1; ~2% lop am -> lop 1 (tien DTD)
y3 = np.where(df.Diabetes_binary.to_numpy() == 1, 2, np.where(rng.random(n) < 0.02, 1, 0))
d3 = df.copy(); d3.insert(0, "Diabetes_012", y3.astype(float)); d3 = d3.drop(columns=["Diabetes_binary"])
d3.to_csv(out / "diabetes_012_health_indicators_BRFSS2015.csv", index=False)
print(f"[synthetic] {df.shape} pos={df.Diabetes_binary.mean():.3f} + file 3 lop -> {out}")

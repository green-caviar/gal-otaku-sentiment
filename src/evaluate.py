"""第2回のポジ／ネガ判定の結果を、混同行列と評価尺度で測り直す（自然言語処理「データと評価」の演習）。

使い方（リポジトリのルートで）:
    python3 src/evaluate.py

入力: data/labeled_data.csv、results/predictions.csv（rule_pred 列）、outputs/zeroshot・persona/run*.csv
ポジを positive とし、正解率と、クラスごと（pos・neg）の適合率・再現率・F値を出す。分母が0の値は「未定義」。
LLM は5回ずつ実行したので、尺度は回ごとに計算し「平均 ± 標本標準偏差（ddof=1）」で示す。
混同行列の合計は「12投稿×5回＝延べ60判定」として別に示す（多数決はしない）。
"""
import csv, statistics, sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
NAN = float("nan")

def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

gold = {r["id"]: r["label"] for r in read_csv(ROOT / "data/labeled_data.csv")}
ids = list(gold)
methods = {"ルール": [{r["id"]: r["rule_pred"] for r in read_csv(ROOT / "results/predictions.csv")}]}
for name, folder in [("LLM zero-shot", "zeroshot"), ("LLM ペルソナ推論", "persona")]:
    paths = sorted((ROOT / "outputs" / folder).glob("run*.csv"), key=lambda p: int(p.stem[3:]))
    methods[name] = [{r["id"]: r["llm_pred"] for r in read_csv(p)} for p in paths]

def counts(pred, pos):  # pos を positive とみなした TP, FP, FN, TN（p.15）
    tp = sum(gold[i] == pos and pred[i] == pos for i in ids)
    fp = sum(gold[i] != pos and pred[i] == pos for i in ids)
    fn = sum(gold[i] == pos and pred[i] != pos for i in ids)
    return tp, fp, fn, len(ids) - tp - fp - fn

def div(a, b):  # 分母0は「未定義」（p.19）
    return a / b if b else NAN

def metrics(pred):  # p.16 の式。F値は 2TP/(2TP+FP+FN)（適合率・再現率から作るのと同じ値）
    tp, fp, fn, tn = counts(pred, "pos")
    m = {"正解率": (tp + tn) / len(ids)}
    for cls in ["pos", "neg"]:  # クラスごと（p.29）
        tp, fp, fn, _ = counts(pred, cls)
        m[f"{cls} 適合率"] = div(tp, tp + fp)
        m[f"{cls} 再現率"] = div(tp, tp + fn)
        m[f"{cls} F値"] = div(2 * tp, 2 * tp + fp + fn)
    return m

def mean_sd(values):
    v = [x for x in values if x == x]  # 未定義（nan）を除く
    if not v:
        return "未定義"
    s = f"{statistics.mean(v):.3f}"
    if len(v) >= 2:
        s += f" ± {statistics.stdev(v):.3f}"  # 標本標準偏差（ddof=1）
    if len(v) < len(values):
        s += f"（未定義を除く。有効 {len(v)}/{len(values)} 回）"
    return s

for name, runs in methods.items():
    print(f"\n## {name}（{len(runs)}回）")
    for k, pred in enumerate(runs, 1):
        tp, fp, fn, tn = counts(pred, "pos")
        print(f"  run{k}: TP={tp} FP={fp} FN={fn} TN={tn}  誤り id={[i for i in ids if pred[i] != gold[i]]}")
    per_run = [metrics(p) for p in runs]
    for key in per_run[0]:
        print(f"  {key}: {mean_sd([m[key] for m in per_run])}")
    if len(runs) > 1:
        t = [sum(c) for c in zip(*(counts(p, "pos") for p in runs))]
        print(f"  合計の混同行列（{len(ids)}投稿×{len(runs)}回＝延べ{len(ids) * len(runs)}判定）: "
              f"TP={t[0]} FP={t[1]} FN={t[2]} TN={t[3]}")
    wrong_posts = {i for p in runs for i in ids if p[i] != gold[i]}
    print(f"  誤りのあった投稿 {len(wrong_posts)} 件、誤判定の延べ {sum(p[i] != gold[i] for p in runs for i in ids)} 件")

# ライブラリで回ごとに検算（p.29）。混同行列は .T で資料（p.15）と同じ「行=出力・列=正解」にそろえる
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
print("\n## 検算（scikit-learn、回ごと）  [[TP, FP], [FN, TN]] / 正解率 / P・R・F は [pos, neg]")
for name, runs in methods.items():
    for k, pred in enumerate(runs, 1):
        y_true = [gold[i] for i in ids]
        y_pred = [pred[i] for i in ids]
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=["pos", "neg"], zero_division=np.nan)
        cm = confusion_matrix(y_true, y_pred, labels=["pos", "neg"]).T.tolist()
        print(f"  {name} run{k}: {cm}  {accuracy_score(y_true, y_pred):.3f}  P={p.round(3)} R={r.round(3)} F={f.round(3)}")

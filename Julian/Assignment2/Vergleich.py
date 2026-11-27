"""
Assignment2_Vergleich.py
Computational Physics WS 2026/27, Assignment 2, Aufgabe 2 (Funktionsapproximation)
 
Mitarbeitende: <Namen hier eintragen>
 
Vergleichsskript fuer die Fragen a) bis c):
  Experiment A: Architektur (Layer x Neuronen) x Aktivierungsfunktion
  Experiment B: Anzahl Datenpunkte x Epochen
  Experiment C: Input-Transformation (Standard / Modulo / sin-cos) fuer Periodizitaet
 
Pro Konfiguration wird mit mehreren Seeds trainiert; in den Plots stehen
Mittelwert und Standardabweichung ueber die Seeds.
 
Kennzahlen (auf einem festen Gitter ueber [-2a, 2a], exakte Funktion als Referenz):
  rmse_in   RMSE innerhalb des Trainingsbereichs [-a, a]
  rmse_out  RMSE ausserhalb (Extrapolation)
  max_err   maximaler Betragsfehler im Trainingsbereich
  jump      |net(a - eps) - net(a + eps)|  (Sprung an der Nahtstelle x = a)
 
Ausgabe: PNG-Plots und results.csv im Ordner OUT_DIR.
"""
 
import csv
import math
import os
import time
 
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
 
from NeuralNetworkTools import Network_Class, Trainings_Testing_Loop
 
 
# =====================================================================
# Konfiguration
# =====================================================================
FUNCTION = "Sinus + Cosinus"        # "Sinus + Cosinus" oder "Wurzel sqrt(|x|)"
 
# Experiment A (Architektur x Aktivierung)
NEURONEN_PRO_LAYER = [4, 8, 16]     # = "hoehe" aus deiner Angabe (Breite eines Layers)
ANZAHL_LAYER = [1, 2, 3]            # = "breite" aus deiner Angabe (Anzahl Hidden Layer)
ACT_FUNC = ["Tanh", "ReLU", "Sigmoid", "LeakyReLU"]
N_FIXED = 400                       # feste Datenpunktzahl in Experiment A
EPOCHS_FIXED = 1000                 # feste Epochenzahl in Experiment A
 
# Experiment B (Datenpunkte x Epochen) mit fester Architektur
NI = [50, 100, 200, 400]
EPOCHS = [10, 100, 1000]
B_HIDDEN = [16, 16]
B_ACT = "Tanh"
 
# Experiment C (Input-Transformation), feste Architektur
RUN_INPUT_MODES = True
C_HIDDEN = [16, 16]
C_ACT = "Tanh"
C_N = 400
C_EPOCHS = 1000
C_HARMONICS = 3
 
# Allgemein
N_SEEDS = 3
LR = 0.01
N_EVAL = 2000                       # Punkte des Auswertungsgitters
EPS_JUMP = 1e-4
OUT_DIR = "Vergleich_Ergebnisse"
 
 
# =====================================================================
# Zielfunktionen, Aktivierungen, Input-Schichten
# =====================================================================
FUNCTIONS = {
    "Sinus + Cosinus": (lambda x: np.sin(x) + 0.5 * np.cos(2 * x) - np.cos(3 * x), np.pi),
    "Wurzel sqrt(|x|)": (lambda x: np.sqrt(np.abs(x)), 1.0),
}
 
ACTIVATIONS = {
    "Tanh": nn.Tanh,
    "ReLU": nn.ReLU,
    "Sigmoid": nn.Sigmoid,
    "LeakyReLU": nn.LeakyReLU,
    "ELU": nn.ELU,
    "GELU": nn.GELU,
    "Swish": nn.SiLU,
}
 
MODE_STANDARD = "Standard (x)"
MODE_MODULO = "Modulo (x mod Periode)"
MODE_SINCOS = "sin/cos-Features"
 
 
class PeriodicInput(nn.Module):
    """x -> [sin(k w x), cos(k w x)], k = 1..K, w = 2 pi / Periode."""
 
    def __init__(self, period, n_harmonics=1):
        super().__init__()
        k = torch.arange(1, n_harmonics + 1, dtype=torch.float32) * 2 * np.pi / period
        self.register_buffer("k", k)
 
    def forward(self, x):
        arg = x * self.k
        return torch.cat([torch.sin(arg), torch.cos(arg)], dim=1)
 
 
class WrapInput(nn.Module):
    """Faltet x ins Grundintervall [-p/2, p/2) zurueck."""
 
    def __init__(self, period):
        super().__init__()
        self.p = period
 
    def forward(self, x):
        return (x + self.p / 2) % self.p - self.p / 2
 
 
def build_model(hidden, act_name, period, input_mode, harmonics):
    """Baut das Netz je nach Input-Modus."""
    act = ACTIVATIONS[act_name]
    if input_mode == MODE_SINCOS:
        core = Network_Class(2 * harmonics, hidden, 1, activation=act)()
        return nn.Sequential(PeriodicInput(period, harmonics), core)
    if input_mode == MODE_MODULO:
        core = Network_Class(1, hidden, 1, activation=act)()
        return nn.Sequential(WrapInput(period), core)
    return Network_Class(1, hidden, 1, activation=act)()
 
 
# =====================================================================
# Ein Trainingslauf + Auswertung
# =====================================================================
def run_one(hidden, act_name, n_points, epochs, seed,
            input_mode=MODE_STANDARD, harmonics=C_HARMONICS):
    """Trainiert ein Netz und gibt (Kennzahlen-Dict, Vorhersage auf dem Auswertungsgitter) zurueck."""
    func, a = FUNCTIONS[FUNCTION]
    torch.manual_seed(seed)
 
    # Daten: n_points gleichverteilt in [-a, a], 80 % Training / 20 % Test
    x = np.linspace(-a, a, n_points, dtype=np.float32).reshape(-1, 1)
    y = func(x).astype(np.float32)
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    n_train = int(0.8 * n_points)
    generator = torch.Generator().manual_seed(seed)
    train_ds, test_ds = torch.utils.data.random_split(
        dataset, [n_train, n_points - n_train], generator=generator
    )
    X_tr, y_tr = train_ds[:]
    X_te, y_te = test_ds[:]
 
    model = build_model(hidden, act_name, 2 * a, input_mode, harmonics)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
 
    t0 = time.time()
    history = Trainings_Testing_Loop(
        epochs, model, X_tr, y_tr, nn.MSELoss(), optimizer,
        inp_Test=X_te, out_Test=y_te, print_every=0
    )
    duration = time.time() - t0
 
    # Auswertung auf festem Gitter ueber [-2a, 2a]
    x_eval = np.linspace(-2 * a, 2 * a, N_EVAL, dtype=np.float32).reshape(-1, 1)
    y_exact = func(x_eval).astype(np.float32)
    model.eval()
    with torch.inference_mode():
        pred = model(torch.from_numpy(x_eval)).numpy()
        edge = torch.tensor([[a - EPS_JUMP], [a + EPS_JUMP]], dtype=torch.float32)
        edge_pred = model(edge).numpy().ravel()
 
    err = pred - y_exact
    inside = np.abs(x_eval) <= a
    metrics = {
        "rmse_in": float(np.sqrt(np.mean(err[inside] ** 2))),
        "rmse_out": float(np.sqrt(np.mean(err[~inside] ** 2))),
        "max_err": float(np.max(np.abs(err[inside]))),
        "jump": float(abs(edge_pred[0] - edge_pred[1])),
        "train_loss": history["train_loss"][-1],
        "test_loss": history["test_loss"][-1],
        "n_params": sum(p.numel() for p in model.parameters()),
        "time_s": duration,
    }
    return metrics, pred
 
 
def make_record(experiment, hidden, act_name, n_points, epochs, seed, input_mode, metrics):
    """Vollstaendiger Datensatz fuer CSV und Auswertung."""
    return {
        "experiment": experiment,
        "function": FUNCTION,
        "layers": len(hidden),
        "neurons": hidden[0],
        "activation": act_name,
        "N": n_points,
        "epochs": epochs,
        "seed": seed,
        "input_mode": input_mode,
        **metrics,
    }
 
 
# =====================================================================
# Experimente
# =====================================================================
def experiment_a():
    """Architektur x Aktivierung (N und Epochen fest)."""
    records = []
    configs = [(L, H, act) for act in ACT_FUNC for L in ANZAHL_LAYER for H in NEURONEN_PRO_LAYER]
    for i, (L, H, act) in enumerate(configs, 1):
        print(f"[A {i}/{len(configs)}] Layer={L}, Neuronen={H}, Aktivierung={act}")
        for seed in range(N_SEEDS):
            m, _ = run_one([H] * L, act, N_FIXED, EPOCHS_FIXED, seed)
            records.append(make_record("A", [H] * L, act, N_FIXED, EPOCHS_FIXED, seed, MODE_STANDARD, m))
    return records
 
 
def experiment_b():
    """Datenpunkte x Epochen (Architektur fest)."""
    records = []
    configs = [(n, e) for e in EPOCHS for n in NI]
    for i, (n, e) in enumerate(configs, 1):
        print(f"[B {i}/{len(configs)}] N={n}, Epochen={e}")
        for seed in range(N_SEEDS):
            m, _ = run_one(B_HIDDEN, B_ACT, n, e, seed)
            records.append(make_record("B", B_HIDDEN, B_ACT, n, e, seed, MODE_STANDARD, m))
    return records
 
 
def experiment_c():
    """Input-Modi (Architektur, N, Epochen fest). Gibt zusaetzlich die Vorhersagen von Seed 0 zurueck."""
    records, preds = [], {}
    for mode in (MODE_STANDARD, MODE_MODULO, MODE_SINCOS):
        print(f"[C] Input-Modus: {mode}")
        for seed in range(N_SEEDS):
            m, pred = run_one(C_HIDDEN, C_ACT, C_N, C_EPOCHS, seed, input_mode=mode)
            records.append(make_record("C", C_HIDDEN, C_ACT, C_N, C_EPOCHS, seed, mode, m))
            if seed == 0:
                preds[mode] = pred
    return records, preds
 
 
# =====================================================================
# Hilfsfunktionen fuer Auswertung und Plots
# =====================================================================
def aggregate(records, keys, metric):
    """Gruppiert nach keys und liefert {schluessel: (mittelwert, std)} ueber die Seeds."""
    groups = {}
    for r in records:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r[metric])
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in groups.items()}
 
 
METRIC_LABEL = {
    "rmse_in": "RMSE innen",
    "rmse_out": "RMSE außen (Extrapolation)",
    "max_err": "max. Fehler innen",
}
 
 
def save(fig, name):
    fig.tight_layout()
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150)
    print("gespeichert:", path)
 
 
def plot_a_heatmaps(records, metric):
    """Heatmaps (Layer x Neuronen) je Aktivierung; Farbe = log10 der Kennzahl, gleiche Skala."""
    agg = aggregate(records, ["activation", "layers", "neurons"], metric)
    vals = np.log10([v[0] for v in agg.values()])
    vmin, vmax = vals.min(), vals.max()
 
    ncols = 2
    nrows = math.ceil(len(ACT_FUNC) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4 * nrows), squeeze=False)
 
    im = None
    for ax, act in zip(axes.ravel(), ACT_FUNC):
        mat = np.array([[agg[(act, L, H)][0] for H in NEURONEN_PRO_LAYER] for L in ANZAHL_LAYER])
        im = ax.imshow(np.log10(mat), origin="lower", cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(len(ANZAHL_LAYER)):
            for j in range(len(NEURONEN_PRO_LAYER)):
                dark = np.log10(mat[i, j]) < (vmin + vmax) / 2
                ax.text(j, i, f"{mat[i, j]:.1e}", ha="center", va="center",
                        color="w" if dark else "k", fontsize=9)
        ax.set_xticks(range(len(NEURONEN_PRO_LAYER)), NEURONEN_PRO_LAYER)
        ax.set_yticks(range(len(ANZAHL_LAYER)), ANZAHL_LAYER)
        ax.set_xlabel("Neuronen pro Hidden Layer")
        ax.set_ylabel("Anzahl Hidden Layer")
        ax.set_title(act)
    for ax in axes.ravel()[len(ACT_FUNC):]:
        ax.axis("off")
 
    fig.colorbar(im, ax=axes.ravel().tolist(), label=f"log10({METRIC_LABEL[metric]})")
    fig.suptitle(f"A: {METRIC_LABEL[metric]} | N={N_FIXED}, {EPOCHS_FIXED} Epochen, "
                 f"Mittel über {N_SEEDS} Seeds")
    fig.savefig(os.path.join(OUT_DIR, f"A_heatmap_{metric}.png"), dpi=150)
    print("gespeichert:", os.path.join(OUT_DIR, f"A_heatmap_{metric}.png"))
 
 
def plot_a_lines(records):
    """RMSE gegen Neuronenzahl; Linien = Aktivierungen; Spalten = Anzahl Layer; Zeilen = innen/aussen."""
    metrics = ["rmse_in", "rmse_out"]
    fig, axes = plt.subplots(2, len(ANZAHL_LAYER), figsize=(4.5 * len(ANZAHL_LAYER), 7),
                             squeeze=False, sharey="row")
    for row, metric in enumerate(metrics):
        agg = aggregate(records, ["activation", "layers", "neurons"], metric)
        for col, L in enumerate(ANZAHL_LAYER):
            ax = axes[row, col]
            for act in ACT_FUNC:
                mean = [agg[(act, L, H)][0] for H in NEURONEN_PRO_LAYER]
                std = [agg[(act, L, H)][1] for H in NEURONEN_PRO_LAYER]
                ax.errorbar(NEURONEN_PRO_LAYER, mean, yerr=std, marker="o", capsize=3, label=act)
            ax.set_yscale("log")
            ax.set_xscale("log", base=2)
            ax.set_xticks(NEURONEN_PRO_LAYER, [str(h) for h in NEURONEN_PRO_LAYER])
            ax.set_xlabel("Neuronen pro Hidden Layer")
            ax.set_ylabel(METRIC_LABEL[metric])
            ax.set_title(f"{L} Hidden Layer")
            ax.grid(True, which="both", alpha=0.4)
            if row == 0 and col == 0:
                ax.legend(fontsize=8)
    fig.suptitle(f"A: Fehler vs. Netzbreite (Mittel ± Std über {N_SEEDS} Seeds)")
    save(fig, "A_lines.png")
 
 
def plot_b(records):
    """RMSE gegen Datenpunkte N; Linien = Epochenzahl; links innen, rechts aussen."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric in zip(axes, ["rmse_in", "rmse_out"]):
        agg = aggregate(records, ["epochs", "N"], metric)
        for e in EPOCHS:
            mean = [agg[(e, n)][0] for n in NI]
            std = [agg[(e, n)][1] for n in NI]
            ax.errorbar(NI, mean, yerr=std, marker="o", capsize=3, label=f"{e} Epochen")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(NI, [str(n) for n in NI])
        ax.set_xlabel("Anzahl Datenpunkte N")
        ax.set_ylabel(METRIC_LABEL[metric])
        ax.grid(True, which="both", alpha=0.4)
        ax.legend()
    fig.suptitle(f"B: Fehler vs. Datenpunkte und Epochen | Netz {B_HIDDEN}, {B_ACT}, "
                 f"Mittel ± Std über {N_SEEDS} Seeds")
    save(fig, "B_datenpunkte_epochen.png")
 
 
def plot_c(records, preds):
    """Links: Kurven der drei Input-Modi (Seed 0); rechts: Kennzahlen als Balken (log)."""
    func, a = FUNCTIONS[FUNCTION]
    x_eval = np.linspace(-2 * a, 2 * a, N_EVAL, dtype=np.float32)
    modes = [MODE_STANDARD, MODE_MODULO, MODE_SINCOS]
 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.axvspan(-a, a, color="0.92", label="Trainingsbereich")
    ax1.plot(x_eval, func(x_eval), "k-", lw=1.5, label="exakt f(x)")
    for mode, style in zip(modes, ["r--", "b--", "g--"]):
        ax1.plot(x_eval, preds[mode].ravel(), style, lw=1.3, label=mode)
    ax1.set_xlabel("x")
    ax1.set_ylabel("f(x)")
    ax1.set_title(f"Netz {C_HIDDEN}, {C_ACT}, {C_EPOCHS} Epochen (Seed 0)")
    ax1.grid(True)
    ax1.legend(fontsize=8)
 
    kennzahlen = [("rmse_in", "RMSE innen"), ("rmse_out", "RMSE außen"), ("jump", "Sprung bei x = a")]
    width = 0.25
    for i, mode in enumerate(modes):
        means, stds = [], []
        for metric, _ in kennzahlen:
            agg = aggregate(records, ["input_mode"], metric)
            means.append(agg[(mode,)][0])
            stds.append(agg[(mode,)][1])
        ax2.bar(np.arange(len(kennzahlen)) + (i - 1) * width, means, width,
                yerr=stds, capsize=3, label=mode)
    ax2.set_xticks(range(len(kennzahlen)), [k[1] for k in kennzahlen])
    ax2.set_yscale("log")
    ax2.set_ylabel("Wert (log)")
    ax2.set_title(f"Mittel ± Std über {N_SEEDS} Seeds")
    ax2.grid(True, axis="y", which="both", alpha=0.4)
    ax2.legend(fontsize=8)
    fig.suptitle("C: Periodizität durch Input-Transformation")
    save(fig, "C_input_modi.png")
 
 
def plot_activations():
    """Plottet die verwendeten Aktivierungsfunktionen (links) und ihre Ableitungen (rechts)."""
    x = torch.linspace(-5, 5, 500, requires_grad=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    # Unterschiedliche Stile/Breiten, weil sich z.B. ReLU und LeakyReLU fuer x > 0
    # exakt ueberlagern (beide y = x bzw. Ableitung 1) und sonst eine Kurve verdecken.
    styles = ["-", "--", "-.", ":", (0, (5, 1)), (0, (1, 1))]
    for i, name in enumerate(ACT_FUNC):
        y = ACTIVATIONS[name]()(x)
        dy, = torch.autograd.grad(y.sum(), x)      # Ableitung per Autograd
        kw = dict(label=name, linestyle=styles[i % len(styles)], linewidth=3.5 - 0.5 * (i % 6))
        ax1.plot(x.detach().numpy(), y.detach().numpy(), **kw)
        ax2.plot(x.detach().numpy(), dy.numpy(), **kw)
    ax1.set_title("Aktivierungsfunktionen σ(x)")
    ax1.set_ylabel("σ(x)")
    ax2.set_title("Ableitungen σ'(x)")
    ax2.set_ylabel("σ'(x)")
    for ax in (ax1, ax2):
        ax.set_xlabel("x")
        ax.grid(True)
        ax.legend()
    save(fig, "Aktivierungsfunktionen.png")
 
 
def write_csv(records):
    path = os.path.join(OUT_DIR, "results.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print("gespeichert:", path)
 
 
# =====================================================================
# Hauptprogramm
# =====================================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_records = []
 
    plot_activations()
 
    rec_a = experiment_a()
    all_records += rec_a
    for metric in ("rmse_in", "rmse_out", "max_err"):
        plot_a_heatmaps(rec_a, metric)
    plot_a_lines(rec_a)
 
    rec_b = experiment_b()
    all_records += rec_b
    plot_b(rec_b)
 
    if RUN_INPUT_MODES:
        rec_c, preds = experiment_c()
        all_records += rec_c
        plot_c(rec_c, preds)
 
    write_csv(all_records)
    plt.show()
 
 
if __name__ == "__main__":
    main()
 
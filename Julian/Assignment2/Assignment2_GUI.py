"""
Assignment2_GUI.py  --  Neural Network Playground
Computational Physics WS 2026/27, Assignment 2, Aufgabe 2 (Funktionsapproximation)

Mitarbeitende: <Namen hier eintragen>

Funktionen der GUI:
  * Hidden Layer, Aktivierungen, Datenpunkte, Epochen, Lernrate, Seed einstellbar
  * Zielfunktionen: f(x) = sin x + 0.5 cos 2x - cos 3x  und  sqrt(|x|)
  * Optional: periodischer Input (sin/cos-Features) -> Netz ist exakt periodisch
  * Plots: Funktionsapproximation vor/nach dem Training (inkl. exakter Kurve und
    Extrapolationsbereich) und Trainingsverlauf
  * RMSE getrennt fuer den Trainingsbereich und fuer den Bereich ausserhalb
  * Matplotlib-Toolbar zum Speichern der Figuren
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading

import numpy as np
import torch
from torch import nn
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from NeuralNetworkTools import Network_Class, Trainings_Testing_Loop


# ------------------------------------------------------------
# Zielfunktionen und Aktivierungsfunktionen
# ------------------------------------------------------------
# Eintrag: Name -> (Funktion, halbe Breite a des Trainingsintervalls [-a, a])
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
    "Swish": nn.SiLU,   # Swish == SiLU in PyTorch
}


class PeriodicInput(nn.Module):
    """
    Fourier-Feature-Eingabeschicht: x -> [sin(k*w*x), cos(k*w*x)] fuer k = 1..K,
    mit w = 2*pi/Periode. Alles, was dahinter kommt, haengt nur noch von diesen
    Features ab und ist damit automatisch periodisch mit der gegebenen Periode.
    """

    def __init__(self, period, n_harmonics=1):
        super().__init__()
        k = torch.arange(1, n_harmonics + 1, dtype=torch.float32) * 2 * np.pi / period
        self.register_buffer("k", k)

    def forward(self, x):                      # x: (N, 1) -> (N, 2K)
        arg = x * self.k
        return torch.cat([torch.sin(arg), torch.cos(arg)], dim=1)


class WrapInput(nn.Module):
    """
    Modulo-Eingabeschicht: faltet x ins Grundintervall [-p/2, p/2) zurueck.
    Das Netz sieht nie Werte ausserhalb davon -> Vorhersage ist periodisch,
    aber an der Nahtstelle (x = +-p/2) nicht automatisch glatt.
    """

    def __init__(self, period):
        super().__init__()
        self.p = period

    def forward(self, x):
        return (x + self.p / 2) % self.p - self.p / 2


# Auswahl fuer den Input des Netzes (Aufgabe c: Periodizitaet)
INPUT_MODES = ["Standard (x)", "Modulo (x mod Periode)", "sin/cos-Features"]


class NetworkApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Neural Network Playground")
        self.root.geometry("1100x820")
        self.root.minsize(850, 650)

        self.results = None
        self.training = False

        self._build_interface()

    def _build_interface(self):
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill=tk.BOTH, expand=True)

        settings = ttk.LabelFrame(main, text="Netzwerk und Training konfigurieren", padding=12)
        settings.pack(side=tk.TOP, fill=tk.X)

        # Eingabefelder
        self.layers_var = tk.StringVar(value="16,16")
        self.activations_var = tk.StringVar(value="Tanh,Tanh")
        self.points_var = tk.IntVar(value=1000)
        self.function_var = tk.StringVar(value="Sinus + Cosinus")
        self.epochs_var = tk.IntVar(value=1000)
        self.lr_var = tk.StringVar(value="0.01")
        self.input_mode_var = tk.StringVar(value=INPUT_MODES[0])
        self.harmonics_var = tk.IntVar(value=1)
        self.seed_var = tk.IntVar(value=0)

        self._add_entry(settings, "Hidden Layer (Neuronen, durch Komma):", self.layers_var, 0)
        self._add_entry(settings, "Aktivierungen (durch Komma):", self.activations_var, 1)

        ttk.Label(settings, text="Zielfunktion:").grid(row=2, column=0, sticky="w", padx=5, pady=5)
        function_box = ttk.Combobox(
            settings, textvariable=self.function_var,
            values=list(FUNCTIONS.keys()), state="readonly", width=27
        )
        function_box.grid(row=2, column=1, sticky="ew", padx=5, pady=5)

        ttk.Label(settings, text="Anzahl Datenpunkte:").grid(row=0, column=2, sticky="w", padx=5, pady=5)
        ttk.Spinbox(settings, from_=50, to=10000, increment=50,
                    textvariable=self.points_var, width=12).grid(row=0, column=3, sticky="w", padx=5, pady=5)

        ttk.Label(settings, text="Epochen:").grid(row=1, column=2, sticky="w", padx=5, pady=5)
        ttk.Spinbox(settings, from_=1, to=50000, increment=100,
                    textvariable=self.epochs_var, width=12).grid(row=1, column=3, sticky="w", padx=5, pady=5)

        ttk.Label(settings, text="Learning Rate:").grid(row=2, column=2, sticky="w", padx=5, pady=5)
        ttk.Entry(settings, textvariable=self.lr_var, width=14).grid(row=2, column=3, sticky="w", padx=5, pady=5)

        # Periodischer Input + Seed
        ttk.Label(settings, text="Input-Transformation:").grid(row=3, column=0, sticky="w", padx=5, pady=5)
        ttk.Combobox(
            settings, textvariable=self.input_mode_var,
            values=INPUT_MODES, state="readonly", width=27
        ).grid(row=3, column=1, sticky="ew", padx=5, pady=5)

        ttk.Label(settings, text="Harmonische K (nur sin/cos):").grid(row=3, column=2, sticky="w", padx=5, pady=5)
        ttk.Spinbox(settings, from_=1, to=20, increment=1,
                    textvariable=self.harmonics_var, width=12).grid(row=3, column=3, sticky="w", padx=5, pady=5)

        ttk.Label(settings, text="Seed:").grid(row=4, column=0, sticky="w", padx=5, pady=5)
        ttk.Entry(settings, textvariable=self.seed_var, width=14).grid(row=4, column=1, sticky="w", padx=5, pady=5)

        for col in (1, 3):
            settings.columnconfigure(col, weight=1)

        controls = ttk.Frame(main)
        controls.pack(fill=tk.X, pady=(10, 6))

        self.train_button = ttk.Button(
            controls, text="Netzwerk trainieren", command=self.start_training
        )
        self.train_button.pack(side=tk.LEFT)

        self.pred_button = ttk.Button(
            controls, text="Funktionsapproximation",
            command=lambda: self.show_plot("prediction"), state=tk.DISABLED
        )
        self.pred_button.pack(side=tk.LEFT, padx=6)

        self.loss_button = ttk.Button(
            controls, text="Trainingsverlauf",
            command=lambda: self.show_plot("loss"), state=tk.DISABLED
        )
        self.loss_button.pack(side=tk.LEFT)

        self.status_var = tk.StringVar(value="Bitte Einstellungen wählen und Training starten.")
        ttk.Label(main, textvariable=self.status_var).pack(anchor="w", pady=(2, 8))

        # Matplotlib-Zeichenfläche im Tkinter-Fenster (+ Toolbar zum Speichern)
        self.figure = Figure(figsize=(8, 5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=main)

        toolbar_frame = ttk.Frame(main)
        toolbar_frame.pack(side=tk.BOTTOM, fill=tk.X)
        NavigationToolbar2Tk(self.canvas, toolbar_frame)

        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    @staticmethod
    def _add_entry(parent, label, variable, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=5, pady=5)
        ttk.Entry(parent, textvariable=variable, width=30).grid(
            row=row, column=1, sticky="ew", padx=5, pady=5
        )

    def _read_settings(self):
        try:
            hidden = [int(v.strip()) for v in self.layers_var.get().split(",") if v.strip()]
            activation_names = [v.strip() for v in self.activations_var.get().split(",") if v.strip()]
            if not hidden or any(n <= 0 for n in hidden):
                raise ValueError("Die Hidden-Layer-Angaben müssen positive ganze Zahlen sein.")

            if len(activation_names) == 1:
                activation_names *= len(hidden)
            if len(activation_names) != len(hidden):
                raise ValueError("Gib entweder eine Aktivierungsfunktion oder genau eine pro Hidden Layer an.")

            unknown = [name for name in activation_names if name not in ACTIVATIONS]
            if unknown:
                raise ValueError("Unbekannte Aktivierungsfunktion: " + ", ".join(unknown))

            points = int(self.points_var.get())
            epochs = int(self.epochs_var.get())
            lr = float(self.lr_var.get())
            harmonics = int(self.harmonics_var.get())
            seed = int(self.seed_var.get())

            if points < 2 or epochs < 1 or lr <= 0:
                raise ValueError("Datenpunkte und Epochen müssen positiv sein; die Lernrate muss größer als 0 sein.")
            if harmonics < 1:
                raise ValueError("Die Anzahl der Harmonischen K muss mindestens 1 sein.")

            return {
                "hidden": hidden,
                "activations": [ACTIVATIONS[name] for name in activation_names],
                "points": points,
                "epochs": epochs,
                "lr": lr,
                "func_name": self.function_var.get(),
                "input_mode": self.input_mode_var.get(),
                "harmonics": harmonics,
                "seed": seed,
            }
        except (ValueError, TypeError) as exc:
            raise ValueError(str(exc))

    def start_training(self):
        if self.training:
            return
        try:
            settings = self._read_settings()
        except ValueError as exc:
            messagebox.showerror("Ungültige Eingabe", str(exc))
            return

        self.training = True
        self.train_button.config(state=tk.DISABLED)
        self.pred_button.config(state=tk.DISABLED)
        self.loss_button.config(state=tk.DISABLED)
        self.status_var.set("Training läuft ...")
        self.figure.clear()
        self.canvas.draw_idle()

        # Training im Hintergrund, damit das Fenster bedienbar bleibt.
        thread = threading.Thread(target=self._train_worker, args=(settings,), daemon=True)
        thread.start()

    def _train_worker(self, s):
        try:
            hidden, activations = s["hidden"], s["activations"]
            points, epochs, lr = s["points"], s["epochs"], s["lr"]

            func, a = FUNCTIONS[s["func_name"]]

            # Reproduzierbarkeit: Seed fuer Netz-Initialisierung und Train/Test-Split
            torch.manual_seed(s["seed"])

            # Trainingsbereich [-a, a] und erweiterter Bereich [-2a, 2a] (Extrapolation).
            # X hat die Form (N, 1), Y ebenfalls (N, 1).
            x_np = np.linspace(-a, a, points, dtype=np.float32).reshape(-1, 1)
            x_ext = np.linspace(-2 * a, 2 * a, 2 * points, dtype=np.float32).reshape(-1, 1)
            y_np = func(x_np).astype(np.float32)
            y_ext_exact = func(x_ext).astype(np.float32)

            X = torch.from_numpy(x_np)
            X_ext = torch.from_numpy(x_ext)
            Y = torch.from_numpy(y_np)

            dataset = torch.utils.data.TensorDataset(X, Y)
            train_size = int(0.8 * len(dataset))
            test_size = len(dataset) - train_size
            generator = torch.Generator().manual_seed(s["seed"])
            train_dataset, test_dataset = torch.utils.data.random_split(
                dataset, [train_size, test_size], generator=generator
            )
            X_train, y_train = train_dataset[:]
            X_test, y_test = test_dataset[:]

            # Netz bauen: je nach Input-Modus (Periode = Intervalllaenge 2a)
            period = 2 * a
            mode = s["input_mode"]
            if mode == "sin/cos-Features":
                core = Network_Class(2 * s["harmonics"], hidden, 1, activation=activations)()
                model = nn.Sequential(PeriodicInput(period, s["harmonics"]), core)
            elif mode == "Modulo (x mod Periode)":
                core = Network_Class(1, hidden, 1, activation=activations)()
                model = nn.Sequential(WrapInput(period), core)
            else:
                model = Network_Class(1, hidden, 1, activation=activations)()

            # Vorhersage VOR dem Training auf dem erweiterten x-Gitter speichern.
            with torch.inference_mode():
                initial_predictions = model(X_ext).detach().cpu().numpy()

            loss_fn = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            history = Trainings_Testing_Loop(
                epochs, model, X_train, y_train, loss_fn, optimizer,
                inp_Test=X_test, out_Test=y_test, print_every=0
            )

            model.eval()
            with torch.inference_mode():
                final_predictions = model(X_ext).detach().cpu().numpy()

            # RMSE getrennt: innerhalb des Trainingsbereichs / ausserhalb (Extrapolation)
            err2 = (final_predictions - y_ext_exact) ** 2
            inside = np.abs(x_ext) <= a
            rmse_in = float(np.sqrt(err2[inside].mean()))
            rmse_out = float(np.sqrt(err2[~inside].mean()))

            test_indices = torch.argsort(X_test[:, 0])

            result = {
                "model": model,
                "history": history,
                "X_train": X_train.detach().cpu().numpy(),
                "y_train": y_train.detach().cpu().numpy(),
                "X_test": X_test[test_indices].detach().cpu().numpy(),
                "y_test": y_test[test_indices].detach().cpu().numpy(),
                "X_ext": x_ext,                       # bereits aufsteigend sortiert
                "y_exact": y_ext_exact,
                "y_initial": initial_predictions,
                "y_final": final_predictions,
                "train_loss": history["train_loss"][-1],
                "test_loss": history["test_loss"][-1],
                "rmse_in": rmse_in,
                "rmse_out": rmse_out,
                "a": a,
                "hidden": hidden,
                "input_mode": s["input_mode"],
                "harmonics": s["harmonics"],
                "func_name": s["func_name"],
            }
            self.root.after(0, self._training_finished, result, None)

        except Exception as exc:
            self.root.after(0, self._training_finished, None, str(exc))

    def _training_finished(self, result, error):
        self.training = False
        self.train_button.config(state=tk.NORMAL)

        if error is not None:
            self.status_var.set("Training fehlgeschlagen.")
            messagebox.showerror("Trainingsfehler", error)
            return

        self.results = result
        self.pred_button.config(state=tk.NORMAL)
        self.loss_button.config(state=tk.NORMAL)
        self.status_var.set(
            f"Fertig | Train-Loss: {result['train_loss']:.3g} | Test-Loss: {result['test_loss']:.3g} | "
            f"RMSE innen: {result['rmse_in']:.3g} | RMSE außen: {result['rmse_out']:.3g}"
        )
        self.show_plot("prediction")

    def show_plot(self, which):
        if self.results is None:
            return

        self.figure.clear()
        r = self.results

        if which == "prediction":
            # Zwei nebeneinanderliegende Plots: links vor, rechts nach dem Training.
            ax_before = self.figure.add_subplot(1, 2, 1)
            ax_after = self.figure.add_subplot(1, 2, 2, sharey=ax_before)

            for ax, y_pred, pred_label in (
                (ax_before, r["y_initial"], "Netz vor Training"),
                (ax_after, r["y_final"], "Netz nach Training"),
            ):
                # Trainingsbereich markieren
                ax.axvspan(-r["a"], r["a"], color="0.92", label="Trainingsbereich")
                # Exakte Funktion im gesamten (erweiterten) Bereich
                ax.plot(r["X_ext"], r["y_exact"], "k-", lw=1.2, label="exakt f(x)")
                # Trainings- und Testpunkte
                ax.scatter(r["X_train"], r["y_train"], s=8, alpha=0.5, label="Training")
                ax.scatter(r["X_test"], r["y_test"], s=8, alpha=0.5, label="Test")
                # Netzwerkvorhersage
                ax.plot(r["X_ext"], y_pred, "r--", lw=1.5, label=pred_label)

                ax.set_xlabel("x")
                ax.set_ylabel("f(x)")
                ax.grid(True)
                ax.legend(fontsize=7)

            ax_before.set_title("Vor dem Lernen")
            ax_after.set_title("Nach dem Lernen")

            mode = r["input_mode"]
            if mode == "sin/cos-Features":
                mode += f" (K={r['harmonics']})"
            self.figure.suptitle(
                f"{r['func_name']} | Netzwerk: {r['hidden']} | {mode}"
            )

        elif which == "loss":
            ax = self.figure.add_subplot(111)
            history = r["history"]
            epochs = np.arange(1, len(history["train_loss"]) + 1)

            # Log-Skala ist nur für positive Loss-Werte definiert.
            train_loss = np.asarray(history["train_loss"], dtype=float)
            ax.plot(epochs, np.maximum(train_loss, 1e-12), label="Train Loss")

            if "test_loss" in history:
                test_loss = np.asarray(history["test_loss"], dtype=float)
                ax.plot(
                    np.arange(1, len(test_loss) + 1),
                    np.maximum(test_loss, 1e-12),
                    label="Test Loss"
                )

            ax.set_yscale("log")
            ax.set_title("Trainingsverlauf")
            ax.set_xlabel("Epoche")
            ax.set_ylabel("Loss (logarithmisch)")
            ax.grid(True, which="both")
            ax.legend()

        self.figure.tight_layout()
        self.canvas.draw_idle()


if __name__ == "__main__":
    root = tk.Tk()
    app = NetworkApp(root)
    root.mainloop()
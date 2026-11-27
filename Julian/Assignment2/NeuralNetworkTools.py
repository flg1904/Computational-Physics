"""
NeuralNetworkTools.py

Training und Plot-Hilfsfunktionen für neuronale Netze.

Beispiel für mehrere Subplots in einer Figure:
    plot(x, y, title="Trainingsdaten")
    plot(x, y_pred, title="Vorhersage")
    plt.show()

Eine neue Figure beginnen:
    plot(x, y2, title="Andere Daten", new_figure=True)
    plot(x, y3, title="Vergleich")
    plt.show()

Jeder Aufruf von plot(...) fügt einen Subplot hinzu.
new_figure=True beginnt eine neue Figure.
"""

import math
import numpy as np
import matplotlib.pyplot as plt

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None


def _numpy(data):
    """Konvertiert PyTorch-Tensoren in NumPy-Arrays."""
    if torch is not None and isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    return np.asarray(data)

def _expand(value, n, default=None):
    if value is None:
        return [default] * n
    if isinstance(value, (list, tuple)):
        if len(value) != n:
            raise ValueError(f"Es werden {n} Einträge erwartet, erhalten: {len(value)}.")
        return list(value)
    return [value] * n

def Network_Class(input_size, hidden, output_size, activation=nn.Tanh):
    """
    Erstellt eine frei konfigurierbare neuronale Netzwerkklasse.

    Parameters
    ----------
    input_size : int
        Anzahl der Input-Neuronen.

    hidden : list
        Anzahl der Neuronen pro Hidden Layer.
        Beispiel: [16, 16] für zwei Hidden Layer.

    output_size : int
        Anzahl der Output-Neuronen.

    activation : nn.Module oder list
        Aktivierungsfunktion für die Hidden Layer.
        Einzelne Funktion: Wird für alle Hidden Layer verwendet.
        Liste: Individuelle Aktivierungsfunktion pro Hidden Layer.
    """

    # Falls nur eine Aktivierungsfunktion übergeben wird,
    # wird diese für alle Hidden Layer verwendet.
    if not isinstance(activation, list):
        activation = [activation] * len(hidden)

    # Überprüfen, ob die Anzahl der Aktivierungsfunktionen stimmt.
    if len(activation) != len(hidden):
        raise ValueError(
            "Die Anzahl der Aktivierungsfunktionen muss "
            "der Anzahl der Hidden Layer entsprechen."
        )

    class NeuralNetwork(nn.Module):

        def __init__(self):
            super().__init__()

            layers = []
            previous_size = input_size

            for neurons, act in zip(hidden, activation):
                layers.append(nn.Linear(previous_size, neurons))
                layers.append(act())
                previous_size = neurons

            layers.append(nn.Linear(previous_size, output_size))

            self.layers = nn.Sequential(*layers)

        def forward(self, x):
            return self.layers(x)

    return NeuralNetwork

# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------

def Trainings_Testing_Loop(
    epochs, model, inp_Train, out_Train, loss_f, optimizer,
    inp_Test=None, out_Test=None, print_every=100
):
    """
    Trainiert ein Modell und berechnet optional den Test-Loss.

    Rückgabe:
        history["train_loss"]: Trainings-Loss pro Epoche
        history["test_loss"]: Test-Loss pro Epoche (falls Testdaten übergeben)
    """
    if (inp_Test is None) != (out_Test is None):
        raise ValueError("inp_Test und out_Test müssen beide angegeben werden.")

    history = {"train_loss": []}
    if inp_Test is not None:
        history["test_loss"] = []

    for epoch in range(epochs):
        model.train()

        # 1. Forward Pass
        y_pred = model(inp_Train)

        # 2. Loss berechnen
        loss = loss_f(y_pred, out_Train)

        # 3. Alte Gradienten zurücksetzen
        optimizer.zero_grad()

        # 4. Backpropagation
        loss.backward()

        # 5. Modellparameter aktualisieren
        optimizer.step()

        train_value = loss.detach().item()
        history["train_loss"].append(train_value)

        # Testen ohne Berechnung/Speicherung von Gradienten
        if inp_Test is not None:
            model.eval()
            with torch.no_grad():
                test_pred = model(inp_Test)
                test_value = loss_f(test_pred, out_Test).item()
            history["test_loss"].append(test_value)

        # if print_every and (epoch % print_every == 0 or epoch == epochs - 1):
        #     message = f"Epoch {epoch + 1}/{epochs} | Train Loss: {train_value:.6g}"
        #     if inp_Test is not None:
        #         message += f" | Test Loss: {history['test_loss'][-1]:.6g}"
        #     print(message)

    if inp_Test is not None:
        model.eval()

    return history


# ---------------------------------------------------------------------
# Plot-Verwaltung
# ---------------------------------------------------------------------
# region Plotten
_current_fig = None
_current_specs = []
_current_axes = []


def reset_plots():
    """Setzt die Plot-Verwaltung zurück. Bereits geöffnete Figures bleiben erhalten."""
    global _current_fig, _current_specs, _current_axes
    _current_fig = None
    _current_specs = []
    _current_axes = []

def _draw_spec(ax, spec):
    """Zeichnet einen gespeicherten Plot-Auftrag auf eine Matplotlib-Achse."""
    ax.clear()
    mode = spec["mode"]
    ax.set_yscale(spec.get("yscale", "linear"))
    if mode == "line":
        ax.plot(spec["x"], spec["y"], spec["fmt"], **spec["kwargs"])
    elif mode == "scatter":
        ax.scatter(spec["x"], spec["y"], **spec["kwargs"])
    elif mode == "errorbar":
        ax.errorbar(
            spec["x"], spec["y"],
            xerr=spec["xerr"], yerr=spec["yerr"],
            fmt=spec["fmt"], **spec["kwargs"]
        )
    elif mode == "multi":
        for series in spec["series"]:
            ax.plot(
                series["x"], series["y"], series["fmt"],
                **series["kwargs"]
            )

    ax.set_title(spec["title"])
    ax.set_xlabel(spec["xlabel"])
    ax.set_ylabel(spec["ylabel"])
    ax.grid(spec["grid"])

    if spec["legend"]:
        ax.legend()

def _add_spec(spec, new_figure=False, figsize=None):
    """Fügt einen gespeicherten Plot-Auftrag als neuen Subplot hinzu."""
    global _current_fig, _current_specs, _current_axes

    if new_figure or _current_fig is None:
        _current_fig = plt.figure(figsize=figsize or (8, 5))
        _current_specs = []
        _current_axes = []

    _current_specs.append(spec)

    # Layout: ein Plot zentriert, ab zwei Plots maximal zwei Spalten.
    n = len(_current_specs)
    ncols = 1 if n == 1 else 2
    nrows = math.ceil(n / ncols)

    _current_fig.clear()
    _current_axes = []

    for i, plot_spec in enumerate(_current_specs):
        ax = _current_fig.add_subplot(nrows, ncols, i + 1)
        _draw_spec(ax, plot_spec)
        _current_axes.append(ax)

    _current_fig.tight_layout()
    return _current_axes[-1]

def plot(
    x, y=None, new_figure=False, title="", xlabel="x", ylabel="y",
    label=None, kind="line", grid=True, figsize=None, **kwargs
):
    """
    Fügt einen Plot als Subplot zur aktuellen Figure hinzu.

    x, y:
        Daten als NumPy-Array, Liste oder PyTorch-Tensor.
        Wenn y=None, werden die Werte von x gegen ihren Index geplottet.

    new_figure:
        False -> Subplot zur aktuellen Figure hinzufügen.
        True  -> neue Figure beginnen.

    kind:
        "line" oder "scatter".

    Weitere Argumente wie color, marker, linewidth oder s werden an
    Matplotlib weitergegeben.
    """
    if y is None:
        y_values = _numpy(x)
        x_values = np.arange(len(y_values))
    else:
        x_values = _numpy(x)
        y_values = _numpy(y)

    kind = kind.lower()
    if kind not in ("line", "scatter"):
        raise ValueError("kind muss 'line' oder 'scatter' sein.")

    spec = {
        "mode": kind,
        "x": x_values,
        "y": y_values,
        "fmt": "-",
        "xerr": None,
        "yerr": None,
        "series": None,
        "title": title,
        "xlabel": xlabel,
        "ylabel": ylabel,
        "grid": grid,
        "legend": label is not None,
        "kwargs": {"label": label, **kwargs},
    }
    return _add_spec(spec, new_figure=new_figure, figsize=figsize)

def Plot_Datenreihe(
    data, titel=None, xlabel="x-Achse", ylabel="y-Achse",
    fmtp="-", error=False, grid=False, label=None,
    new_figure=False, figsize=None, **kwargs
):
    """
    Plottet eine Datenreihe als Subplot.

    Datenformat wie in Fehlerberechnung.py:
        [x, y]
        [x, y, y_error]
        [x, y, y_error, x_error]

    error=True oder error="b": Fehlerbalken, sofern Fehlerdaten vorhanden sind.
    """
    if isinstance(data, np.ndarray):
        x, y = data[:, 0], data[:, 1]
        yerr = data[:, 2] if data.shape[1] >= 3 else None
        xerr = data[:, 3] if data.shape[1] >= 4 else None
    else:
        if len(data) < 2:
            raise ValueError("data muss mindestens x- und y-Werte enthalten.")
        x, y = data[0], data[1]
        yerr = data[2] if len(data) >= 3 else None
        xerr = data[3] if len(data) >= 4 else None

    x, y = _numpy(x), _numpy(y)
    yerr = None if yerr is None else _numpy(yerr)
    xerr = None if xerr is None else _numpy(xerr)

    show_error = error is True or (
        isinstance(error, str) and error.lower() == "b"
    )

    spec = {
        "mode": "errorbar" if show_error and (yerr is not None or xerr is not None) else "line",
        "x": x,
        "y": y,
        "xerr": xerr,
        "yerr": yerr,
        "fmt": fmtp,
        "series": None,
        "title": titel or "",
        "xlabel": xlabel,
        "ylabel": ylabel,
        "grid": grid,
        "legend": label is not None,
        "kwargs": {"label": label, **kwargs},
    }
    return _add_spec(spec, new_figure=new_figure, figsize=figsize)

def Mehrere_Datenreihen_ein_Plot(
    data_list, titel="", xlabel="x-Achse", ylabel="y-Achse",
    fmtp="-", labels=None, grid=False, new_figure=False,
    figsize=None, linewidth=2
):
    """
    Zeichnet mehrere Datenreihen gemeinsam in EINEM Subplot.

    data_list: Liste von Datenreihen; jede Datenreihe ist [x, y].
    fmtp, labels und linewidth können Einzelwerte oder Listen sein.
    """
    n = len(data_list)
    formats = _expand(fmtp, n, "-")
    label_values = _expand(labels, n, None)
    widths = _expand(linewidth, n, 2)

    series = []
    for i, data in enumerate(data_list):
        if isinstance(data, np.ndarray):
            x, y = data[:, 0], data[:, 1]
        else:
            x, y = data[0], data[1]

        series.append({
            "x": _numpy(x),
            "y": _numpy(y),
            "fmt": formats[i],
            "kwargs": {
                "label": label_values[i],
                "linewidth": widths[i]
            }
        })

    spec = {
        "mode": "multi",
        "x": None,
        "y": None,
        "xerr": None,
        "yerr": None,
        "fmt": "-",
        "series": series,
        "title": titel,
        "xlabel": xlabel,
        "ylabel": ylabel,
        "grid": grid,
        "legend": any(label is not None for label in label_values),
        "kwargs": {},
    }
    return _add_spec(spec, new_figure=new_figure, figsize=figsize)

def plot_training_history(history, new_figure=False, title="Trainingsverlauf"):
    """Plottet den Trainings-Loss und optional den Test-Loss mit logarithmischer y-Achse."""
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    series = [{
        "x": epochs,
        "y": _numpy(history["train_loss"]),
        "fmt": "-",
        "kwargs": {"label": "Train Loss"}
    }]

    if "test_loss" in history:
        series.append({
            "x": np.arange(1, len(history["test_loss"]) + 1),
            "y": _numpy(history["test_loss"]),
            "fmt": "-",
            "kwargs": {"label": "Test Loss"}
        })

    spec = {
        "mode": "multi",
        "x": None, "y": None, "xerr": None, "yerr": None,
        "fmt": "-", "series": series,
        "title": title, "xlabel": "Epoche", "ylabel": "Loss",
        "grid": True, "legend": True, "kwargs": {},
        "yscale": "log"
    }
    
    return _add_spec(spec, new_figure=new_figure)
#endregion
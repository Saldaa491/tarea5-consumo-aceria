# -*- coding: utf-8 -*-
"""
TAREA 5 - Fundamentos de Análisis Cuantitativo (553318631) - UNAD  ·  VERSIÓN 2.0
Caso: consumo de energía eléctrica de una acería (DAEWOO Steel, Corea del Sur)
Estudiante: Adrián Saldaña Pacheco | Tutor: Andrés Felipe Valencia

Pregunta: durante 2018, ¿cuánta más energía consume en promedio un día hábil
que un día de fin de semana, cómo se reparte el consumo durante el día y qué
tan bien se puede pronosticar el consumo diario?

Datos REALES: Sathishkumar V E, Shin y Cho (2021), UCI Machine Learning
Repository, https://doi.org/10.24432/C52G8C  (licencia CC BY 4.0).

Uso:
    python tarea5_aceria.py                    # busca datos/Steel_industry_data.csv
    python tarea5_aceria.py --csv ruta.csv     # usa otro archivo

Salidas (carpeta resultados/): figuras/*.png, tablas/*.csv, resultados.json
Todas las cifras del informe salen de resultados.json.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score

AQUI = Path(__file__).resolve().parent
SALIDA = AQUI / "resultados"
FIG = SALIDA / "figuras"
TAB = SALIDA / "tablas"

DIAS_ES = {"Monday": "Lunes", "Tuesday": "Martes", "Wednesday": "Miércoles",
           "Thursday": "Jueves", "Friday": "Viernes", "Saturday": "Sábado",
           "Sunday": "Domingo"}
ORDEN = list(DIAS_ES.values())
AZUL, NARANJA, VERDE, GRIS = "#1F5A7A", "#C0561F", "#3C8D5A", "#8A9BA5"
SEMILLA = 0


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------
def es(valor, dec=2):
    """Formato español: punto de miles y coma decimal (3.228,05)."""
    s = f"{valor:,.{dec}f}"
    return s.translate(str.maketrans(",.", ".,"))


def coincide(a, b, tol=1e-9):
    return bool(abs(a - b) <= tol * max(1.0, abs(b)))


def rangos(horas):
    """[8,9,10,11,13,14] -> ['8:00 a 12:00', '13:00 a 15:00'] (hora de inicio de lectura)."""
    horas, out = sorted(int(h) for h in horas), []
    for h in horas:
        if out and h == out[-1][1]:
            out[-1][1] = h + 1
        else:
            out.append([h, h + 1])
    return [f"{a}:00 a {b}:00" for a, b in out]


# ----------------------------------------------------------------------------
# 1. Lectura y validación
# ----------------------------------------------------------------------------
def localizar_csv(arg):
    candidatos = [Path(arg)] if arg else []
    candidatos += [AQUI / "datos" / "Steel_industry_data.csv",
                   AQUI / "Steel_industry_data.csv",
                   Path.cwd() / "Steel_industry_data.csv"]
    for c in candidatos:
        if c.is_file():
            return c
    sys.exit("No encuentro Steel_industry_data.csv. Descárgalo de "
             "https://archive.ics.uci.edu/dataset/851 y ponlo en datos/.")


def leer(ruta):
    d = pd.read_csv(ruta)
    esperadas = ["date", "Usage_kWh", "Lagging_Current_Reactive.Power_kVarh",
                 "Leading_Current_Reactive_Power_kVarh", "CO2(tCO2)",
                 "Lagging_Current_Power_Factor", "Leading_Current_Power_Factor",
                 "NSM", "WeekStatus", "Day_of_week", "Load_Type"]
    if list(d.columns) != esperadas:
        sys.exit(f"Las columnas no coinciden con el archivo original: {list(d.columns)}")
    d["t"] = pd.to_datetime(d["date"], format="%d/%m/%Y %H:%M")
    d["dia"] = d["t"].dt.normalize()
    d["Día"] = d["Day_of_week"].map(DIAS_ES)
    # Hora de inicio de cada lectura de 15 min, suponiendo que la marca es el cierre del intervalo
    d["hora_ini"] = ((d["NSM"] - 900) % 86400) // 3600
    return d


def validar(d):
    por_dia = d.groupby("dia").size()
    fin_semana = d["Day_of_week"].isin(["Saturday", "Sunday"])
    c = {
        "filas": int(len(d)),
        "columnas": 11,
        "vacios": int(d.isna().sum().sum()),
        "filas_repetidas": int(d.drop(columns=["t", "dia", "Día", "hora_ini"]).duplicated().sum()),
        "marcas_horarias_repetidas": int(d["date"].duplicated().sum()),
        "dias": int(d["dia"].nunique()),
        "lecturas_por_dia_min": int(por_dia.min()),
        "lecturas_por_dia_max": int(por_dia.max()),
        "dia_incoherente": int((d["t"].dt.day_name() != d["Day_of_week"]).sum()),
        "weekstatus_incoherente": int((d["WeekStatus"] != np.where(fin_semana, "Weekend", "Weekday")).sum()),
        "nsm_incoherente": int((d["NSM"] != d["t"].dt.hour * 3600 + d["t"].dt.minute * 60).sum()),
        "consumo_negativo": int((d["Usage_kWh"] < 0).sum()),
        "consumo_cero": int((d["Usage_kWh"] == 0).sum()),
        "primera_fecha": str(d["dia"].min().date()),
        "ultima_fecha": str(d["dia"].max().date()),
    }
    ok = (c["filas"] == 35040 and c["vacios"] == 0 and c["filas_repetidas"] == 0
          and c["dias"] == 365 and c["lecturas_por_dia_min"] == 96 == c["lecturas_por_dia_max"]
          and c["dia_incoherente"] == 0 and c["weekstatus_incoherente"] == 0
          and c["nsm_incoherente"] == 0 and c["consumo_negativo"] == 0)
    c["superado"] = bool(ok)
    if not ok:
        print("ADVERTENCIA: el archivo no coincide con lo esperado:", c)
    return c


# ----------------------------------------------------------------------------
# 2. Tabla diaria, resumen, perfil horario
# ----------------------------------------------------------------------------
def tabla_diaria(d):
    return d.groupby("dia").agg(kwh=("Usage_kWh", "sum"), WeekStatus=("WeekStatus", "first"),
                                Día=("Día", "first"), lecturas=("Usage_kWh", "count"))


def resumen_por_dia(dd):
    r = dd.groupby("Día")["kwh"].agg(["count", "sum", "mean", "std", "median", "min", "max"])
    r = r.reindex(ORDEN)
    r.columns = ["Días", "kWh acumulados", "Promedio diario (kWh)", "Desv. est.",
                 "Mediana", "Mínimo", "Máximo"]
    return r


def perfil_horario(d):
    p = d.groupby(["WeekStatus", "hora_ini"])["Usage_kWh"].mean().unstack(0)
    p.columns = ["Día hábil", "Fin de semana"]
    return p


# ----------------------------------------------------------------------------
# 3. Ejercicios a mano (Python puro) comprobados con NumPy / SciPy
# ----------------------------------------------------------------------------
def ejercicio_1(d):
    """Descriptiva de 8 lecturas consecutivas (martes 2-ene-2018, 10:00 a 11:45)."""
    sub = d[(d["date"].str.startswith("02/01/2018")) & d["NSM"].between(36000, 42300)]
    marcas = sub["date"].str[-5:].tolist()
    x = [round(float(v), 2) for v in sub["Usage_kWh"]]
    n = len(x)
    suma = sum(x)
    media = suma / n
    xs = sorted(x)
    mediana = (xs[n // 2 - 1] + xs[n // 2]) / 2
    dev = [v - media for v in x]
    ssq = sum(v * v for v in dev)
    var = ssq / (n - 1)
    sd = math.sqrt(var)
    cv = sd / media
    xa = np.array(x)
    comp = {"media": float(xa.mean()), "mediana": float(np.median(xa)),
            "varianza": float(xa.var(ddof=1)), "desv": float(xa.std(ddof=1))}
    ok = (n == 8 and coincide(media, comp["media"]) and coincide(mediana, comp["mediana"])
          and coincide(var, comp["varianza"]) and coincide(sd, comp["desv"]))
    return dict(marcas=marcas, x=x, n=n, suma=suma, media=media, ordenados=xs,
                mediana=mediana, desviaciones=dev, ssq=ssq, varianza=var, desv=sd,
                cv=cv, marca_max=marcas[int(np.argmax(x))], marca_min=marcas[int(np.argmin(x))],
                software=comp, coincide=bool(ok))


def ejercicio_2(dd):
    """Promedio diario hábil vs fin de semana, diferencia relativa e IC de Welch."""
    hab = dd[dd["WeekStatus"] == "Weekday"]["kwh"]
    fin = dd[dd["WeekStatus"] == "Weekend"]["kwh"]
    s1, n1 = float(hab.sum()), int(hab.count())
    s2, n2 = float(fin.sum()), int(fin.count())
    m1, m2 = s1 / n1, s2 / n2
    dif = m1 - m2
    rel = dif / m2 * 100
    razon = m1 / m2
    sd1, sd2 = float(hab.std(ddof=1)), float(fin.std(ddof=1))
    se = math.sqrt(sd1 ** 2 / n1 + sd2 ** 2 / n2)
    gl = (sd1 ** 2 / n1 + sd2 ** 2 / n2) ** 2 / (
        (sd1 ** 2 / n1) ** 2 / (n1 - 1) + (sd2 ** 2 / n2) ** 2 / (n2 - 1))
    tcrit = float(stats.t.ppf(0.975, gl))
    ic = (dif - tcrit * se, dif + tcrit * se)
    welch = stats.ttest_ind(hab, fin, equal_var=False)
    soft = {"media_habil": float(hab.mean()), "media_fin": float(fin.mean()),
            "dif_rel": float((hab.mean() / fin.mean() - 1) * 100)}
    ok = (coincide(m1, soft["media_habil"]) and coincide(m2, soft["media_fin"])
          and coincide(rel, soft["dif_rel"]))
    return dict(suma_habil=s1, n_habil=n1, media_habil=m1, desv_habil=sd1,
                suma_fin=s2, n_fin=n2, media_fin=m2, desv_fin=sd2,
                dif=dif, rel=rel, razon=razon, se=se, gl=float(gl), tcrit=tcrit,
                ic_inf=ic[0], ic_sup=ic[1], t=float(welch.statistic),
                p=float(welch.pvalue), software=soft, coincide=bool(ok))


# ----------------------------------------------------------------------------
# 4. Pronóstico del consumo diario (entrenamiento ene-sep, prueba oct-dic)
# ----------------------------------------------------------------------------
def _x_lineal(idx, lag7):
    X = pd.get_dummies(pd.Categorical(idx.dayofweek, categories=range(7))).astype(float).to_numpy()
    return np.column_stack([X, lag7])


def pronostico(dd):
    """Cuatro modelos declarados de antemano; se reportan todos sobre la prueba (sin elegir con ella)."""
    s = dd["kwh"]
    corte = s.index[int(round(len(s) * 0.75))]
    train, test = s[s.index < corte], s[s.index >= corte]
    media_dia = train.groupby(train.index.dayofweek).mean()
    preds = {
        "A. Promedio general de entrenamiento": pd.Series(train.mean(), index=test.index),
        "B. Promedio del mismo día de la semana": pd.Series(test.index.dayofweek.map(media_dia).to_numpy(float), index=test.index),
        "C. Mismo día de la semana anterior": s.shift(7).loc[test.index],
    }
    lag = s.shift(7)
    tr = train.index[7:]
    modelo = LinearRegression(fit_intercept=False).fit(_x_lineal(tr, lag.loc[tr].to_numpy()), train.loc[tr].to_numpy())
    preds["D. Regresión lineal (día + semana anterior)"] = pd.Series(
        modelo.predict(_x_lineal(test.index, lag.loc[test.index].to_numpy())), index=test.index)
    filas = []
    for nombre, p in preds.items():
        e = test - p
        filas.append(dict(modelo=nombre, mae=float(e.abs().mean()), rmse=float(math.sqrt((e ** 2).mean())),
                          sesgo=float(e.mean())))
    mejor = min(filas, key=lambda f: f["mae"])
    base = filas[1]
    # Ejercicio 3 a mano: errores del modelo B en los primeros 8 días de prueba
    idx8 = test.index[:8]
    real = [round(float(test.loc[i]), 2) for i in idx8]
    pred = [round(float(preds["B. Promedio del mismo día de la semana"].loc[i]), 2) for i in idx8]
    err = [r - p for r, p in zip(real, pred)]
    mae = sum(abs(e) for e in err) / 8
    rmse = math.sqrt(sum(e * e for e in err) / 8)
    mae_sw = float(np.mean(np.abs(np.array(real) - np.array(pred))))
    rmse_sw = float(math.sqrt(np.mean((np.array(real) - np.array(pred)) ** 2)))
    ej3 = dict(fechas=[str(i.date()) for i in idx8], dias=[DIAS_ES[i.day_name()] for i in idx8],
               real=real, pred=pred, err=err, mae=mae, rmse=rmse,
               software=dict(mae=mae_sw, rmse=rmse_sw),
               coincide=bool(coincide(mae, mae_sw, 1e-9) and coincide(rmse, rmse_sw, 1e-9)))
    out = dict(corte=str(corte.date()), n_train=int(len(train)), n_test=int(len(test)),
               media_test=float(test.mean()), modelos=filas, mejor=mejor["modelo"],
               mejor_mae=mejor["mae"], base_mae=base["mae"],
               mejora_vs_base_pct=float((base["mae"] - mejor["mae"]) / base["mae"] * 100),
               mae_rel_mejor_pct=float(mejor["mae"] / test.mean() * 100), ej3=ej3)
    return out, test, preds


# ----------------------------------------------------------------------------
# 5. Agrupamiento de días por perfil horario (K-Means)
# ----------------------------------------------------------------------------
def agrupamiento(d, dd):
    m = d.groupby(["dia", "hora_ini"])["Usage_kWh"].sum().unstack(1)  # 365 x 24, kWh por hora
    X = m.to_numpy()
    sil = {}
    for k in range(2, 6):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit(X)
        sil[k] = float(silhouette_score(X, km.labels_))
    k = max(sil, key=sil.get)
    km = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit(X)
    etiqueta = pd.Series(km.labels_, index=m.index)
    prom = pd.Series(X.sum(axis=1), index=m.index).groupby(etiqueta).mean()
    orden = list(prom.sort_values(ascending=False).index)  # grupo 1 = mayor consumo
    nuevo = {viejo: i + 1 for i, viejo in enumerate(orden)}
    g = etiqueta.map(nuevo)
    cent = pd.DataFrame(km.cluster_centers_, columns=m.columns)
    cent.index = [nuevo[i] for i in range(k)]
    cent = cent.sort_index()
    filas = []
    for c in range(1, k + 1):
        dias = g[g == c].index
        sub = dd.loc[dias]
        filas.append(dict(grupo=c, dias=int(len(dias)), kwh_dia=float(sub["kwh"].mean()),
                          pct_fin_semana=float((sub["WeekStatus"] == "Weekend").mean() * 100),
                          pct_habil=float((sub["WeekStatus"] == "Weekday").mean() * 100)))
    cruce = pd.crosstab(dd["Día"], g.reindex(dd.index)).reindex(ORDEN).fillna(0).astype(int)
    return dict(k=int(k), silhouette={str(a): b for a, b in sil.items()}, silhouette_k=sil[k],
                grupos=filas, cruce=cruce.reset_index().to_dict("records")), cent, g


# ----------------------------------------------------------------------------
# 6. Gráficas
# ----------------------------------------------------------------------------
def estilo(ax):
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def miles(ax):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: es(v, 0)))


def fig_promedios_dia(r):
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    prom = r["Promedio diario (kWh)"]
    barras = ax.bar(ORDEN, prom, color=[AZUL] * 5 + [NARANJA] * 2, width=0.62)
    for b, v, n in zip(barras, prom, r["Días"]):
        ax.annotate(es(v, 0), (b.get_x() + b.get_width() / 2, v), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=9)
        ax.annotate(f"({int(n)} días)", (b.get_x() + b.get_width() / 2, 0), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=8, color="white")
    ax.set_title("Consumo diario promedio de energía por día de la semana, 2018", loc="left", fontweight="bold", fontsize=11)
    ax.set_ylabel("Energía por día (kWh/día)")
    ax.set_ylim(0, prom.max() * 1.15)
    miles(ax); estilo(ax)
    fig.tight_layout(); fig.savefig(FIG / "fig1_promedio_por_dia.png", dpi=170); plt.close(fig)


def fig_perfil(p, nh, nf):
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.plot(p.index, p["Día hábil"], color=AZUL, marker="o", ms=4, label=f"Día hábil ({nh} días)")
    ax.plot(p.index, p["Fin de semana"], color=NARANJA, marker="s", ms=4, label=f"Fin de semana ({nf} días)")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hora de inicio de la lectura (0 = medianoche)")
    ax.set_ylabel("Energía por lectura de 15 min (kWh)")
    ax.set_title("Perfil horario: consumo promedio por lectura de 15 minutos, 2018", loc="left", fontweight="bold", fontsize=11)
    ax.legend(frameon=False); estilo(ax)
    fig.tight_layout(); fig.savefig(FIG / "fig2_perfil_horario.png", dpi=170); plt.close(fig)


def fig_cajas(dd, nh, nf):
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    datos = [dd[dd["WeekStatus"] == "Weekday"]["kwh"], dd[dd["WeekStatus"] == "Weekend"]["kwh"]]
    bp = ax.boxplot(datos, tick_labels=[f"Día hábil\n({nh} días)", f"Fin de semana\n({nf} días)"],
                    patch_artist=True, widths=0.5)
    for parche, c in zip(bp["boxes"], (AZUL, NARANJA)):
        parche.set(facecolor=c, alpha=0.55)
    for m in bp["medians"]:
        m.set(color="black")
    ax.set_title("Distribución del consumo diario: día hábil vs fin de semana, 2018", loc="left", fontweight="bold", fontsize=11)
    ax.set_ylabel("Energía por día (kWh/día)")
    miles(ax); estilo(ax)
    fig.tight_layout(); fig.savefig(FIG / "fig3_distribucion_diaria.png", dpi=170); plt.close(fig)


def fig_serie(dd):
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    hab, fin = dd[dd["WeekStatus"] == "Weekday"], dd[dd["WeekStatus"] == "Weekend"]
    ax.scatter(hab.index, hab["kwh"], s=9, color=AZUL, label="Día hábil")
    ax.scatter(fin.index, fin["kwh"], s=9, color=NARANJA, label="Fin de semana")
    ax.set_title("Consumo de energía de cada día de 2018", loc="left", fontweight="bold", fontsize=11)
    ax.set_ylabel("Energía por día (kWh/día)")
    miles(ax); ax.legend(frameon=False, ncol=2); estilo(ax)
    fig.tight_layout(); fig.savefig(FIG / "fig4_serie_diaria.png", dpi=170); plt.close(fig)


def fig_pronostico(test, preds, nombre_mejor, nombre_base):
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.plot(test.index, test, color="black", lw=1.2, label="Real")
    ax.plot(test.index, preds[nombre_base], color=GRIS, lw=1.2, label="B. Promedio del mismo día")
    if nombre_mejor != nombre_base:
        ax.plot(test.index, preds[nombre_mejor], color=VERDE, lw=1.2, label=nombre_mejor)
    ax.set_title("Pronóstico del consumo diario en el período de prueba", loc="left", fontweight="bold", fontsize=11)
    ax.set_ylabel("Energía por día (kWh/día)")
    miles(ax); ax.legend(frameon=False, fontsize=8); estilo(ax)
    fig.autofmt_xdate()
    fig.tight_layout(); fig.savefig(FIG / "fig5_pronostico.png", dpi=170); plt.close(fig)


def fig_grupos(cent, info):
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    colores = [AZUL, NARANJA, VERDE, "#7A4E9C", GRIS]
    for c, fila in cent.iterrows():
        g = info["grupos"][c - 1]
        ax.plot(fila.index, fila.values, marker="o", ms=3, color=colores[(c - 1) % 5],
                label=f"Grupo {c} ({g['dias']} días, {es(g['kwh_dia'], 0)} kWh/día)")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hora de inicio (0 = medianoche)")
    ax.set_ylabel("Energía por hora (kWh)")
    ax.set_title("Perfil horario típico de cada grupo de días (K-Means)", loc="left", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, fontsize=8); estilo(ax)
    fig.tight_layout(); fig.savefig(FIG / "fig6_grupos.png", dpi=170); plt.close(fig)


def fig_pitch(res):
    e2, h, pr, ag = res["ej2"], res["hallazgos"], res["pronostico"], res["agrupamiento"]
    fig = plt.figure(figsize=(11.2, 6.3))
    fig.text(0.05, 0.93, "OPERACIONES / ENERGÍA ELÉCTRICA · ACERÍA 2018", fontsize=10, color=AZUL, fontweight="bold")
    fig.text(0.05, 0.855, f"Un día hábil consumió {es(e2['rel'], 0)} % más energía\nque un día de fin de semana",
             fontsize=21, fontweight="bold", color="#17333D", va="center")
    ax = fig.add_axes([0.07, 0.17, 0.40, 0.55])
    vals = [e2["media_habil"], e2["media_fin"]]
    b = ax.bar([f"Día hábil\n({e2['n_habil']} días)", f"Fin de semana\n({e2['n_fin']} días)"], vals, color=[AZUL, NARANJA], width=0.55)
    for rect, v in zip(b, vals):
        ax.annotate(es(v, 0) + " kWh", (rect.get_x() + rect.get_width() / 2, v), xytext=(0, 5),
                    textcoords="offset points", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylim(0, vals[0] * 1.18)
    ax.set_ylabel("Energía por día (kWh/día)")
    miles(ax); estilo(ax)
    cuadros = [
        ("Pregunta", "¿Cuánta más energía consume un día hábil que uno de fin de semana,\ny cuándo se concentra el consumo?"),
        ("Hallazgo", f"Promedio diario: {es(e2['media_habil'], 0)} kWh (hábil) frente a {es(e2['media_fin'], 0)} kWh (fin de semana):\n"
                     f"+{es(e2['dif'], 0)} kWh por día. IC 95 %: {es(e2['ic_inf'], 0)} a {es(e2['ic_sup'], 0)} kWh.\n"
                     f"Día más bajo: {h['dia_menor']} ({es(h['dia_menor_prom'], 0)} kWh/día).\n"
                     f"Pronóstico diario: error medio de {es(pr['mejor_mae'], 0)} kWh ({es(pr['mae_rel_mejor_pct'], 0)} %)."),
        ("Recomendación", "Programar mantenimiento y cargas flexibles en fin de semana,\n"
                          "y vigilar los picos de las franjas de mayor consumo en días hábiles.\n"
                          "Falta: tarifa, potencia contratada y calendario de producción."),
    ]
    y = 0.70
    for titulo, texto in cuadros:
        fig.text(0.53, y, titulo, fontsize=12, fontweight="bold", color=AZUL)
        fig.text(0.53, y - 0.035, texto, fontsize=10.5, color="#17333D", va="top")
        y -= 0.21
    fig.text(0.05, 0.03, "Fuente: Sathishkumar V E, Shin y Cho (2021), UCI. 35.040 lecturas de 15 min, 365 días. Cálculos propios.",
             fontsize=8.5, color="#3B5057")
    fig.savefig(FIG / "pitch_diapositiva.png", dpi=170)
    fig.savefig(FIG / "pitch_diapositiva.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 7. Principal
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="ruta del archivo Steel_industry_data.csv")
    args = ap.parse_args()
    for carpeta in (FIG, TAB):
        carpeta.mkdir(parents=True, exist_ok=True)

    ruta = localizar_csv(args.csv)
    print("Archivo:", ruta)
    d = leer(ruta)
    ctrl = validar(d)
    print("Controles de calidad:", json.dumps(ctrl, ensure_ascii=False, indent=1))

    dd = tabla_diaria(d)
    r = resumen_por_dia(dd)
    p = perfil_horario(d)
    r.round(2).to_csv(TAB / "resumen_por_dia.csv", encoding="utf-8-sig")
    p.round(3).to_csv(TAB / "perfil_horario.csv", encoding="utf-8-sig")
    dd.to_csv(TAB / "consumo_diario.csv", encoding="utf-8-sig")

    e1, e2 = ejercicio_1(d), ejercicio_2(dd)
    pron, test, preds = pronostico(dd)
    agr, cent, grupos = agrupamiento(d, dd)
    e3 = pron["ej3"]
    cent.round(2).to_csv(TAB / "centroides_grupos.csv", encoding="utf-8-sig")
    grupos.rename("grupo").to_csv(TAB / "grupo_por_dia.csv", encoding="utf-8-sig")

    hab_p = p["Día hábil"]
    umbral = 40.0
    horas_pico = [int(h) for h in hab_p.index[hab_p >= umbral]]
    habiles = dd[dd["WeekStatus"] == "Weekday"]
    bajos = habiles.nsmallest(10, "kwh")
    prom = r["Promedio diario (kWh)"]
    quant = lambda s: [float(v) for v in s.quantile([.25, .5, .75])]
    hall = dict(
        dia_mayor=str(prom.idxmax()), dia_mayor_prom=float(prom.max()),
        dia_menor=str(prom.idxmin()), dia_menor_prom=float(prom.min()),
        habil_menor=str(prom.loc[ORDEN[:5]].idxmin()), habil_menor_prom=float(prom.loc[ORDEN[:5]].min()),
        habil_mayor=str(prom.loc[ORDEN[:5]].idxmax()), habil_mayor_prom=float(prom.loc[ORDEN[:5]].max()),
        domingo_prom=float(prom.loc["Domingo"]), sabado_prom=float(prom.loc["Sábado"]),
        menor_vs_mayor_pct=float(prom.min() / prom.max() * 100),
        sd_habil_min=float(r.loc[ORDEN[:5], "Desv. est."].min()), sd_habil_max=float(r.loc[ORDEN[:5], "Desv. est."].max()),
        sabado_max=float(r.loc["Sábado", "Máximo"]),
        umbral_pico=umbral, horas_pico=horas_pico, rangos_pico=rangos(horas_pico),
        pico_habil_hora=int(hab_p.idxmax()), pico_habil_valor=float(hab_p.max()),
        valle_mediodia=float(hab_p.loc[12]),
        madrugada_2_7=float(hab_p.loc[[2, 3, 4, 5, 6]].mean()),
        noche_21_1_min=float(hab_p.loc[[21, 22, 23, 0]].min()), noche_21_1_max=float(hab_p.loc[[21, 22, 23, 0]].max()),
        fin_semana_9=float(p.loc[9, "Fin de semana"]), habil_9=float(hab_p.loc[9]),
        lectura_maxima=float(d["Usage_kWh"].max()),
        lectura_maxima_marca=str(d.loc[d["Usage_kWh"].idxmax(), "date"]),
        consumo_total_kwh=float(d["Usage_kWh"].sum()),
        pct_energia_en_fin_de_semana=float(e2["suma_fin"] / (e2["suma_habil"] + e2["suma_fin"]) * 100),
        habiles_bajos=[dict(fecha=str(i.date()), dia=row["Día"], kwh=float(row["kwh"])) for i, row in bajos.iterrows()],
        n_habiles_bajo_500=int((habiles["kwh"] < 500).sum()),
        q_habil=quant(habiles["kwh"]), q_fin=quant(dd[dd["WeekStatus"] == "Weekend"]["kwh"]),
        co2_cero_pct=float((d["CO2(tCO2)"] == 0).mean() * 100),
    )
    res = dict(controles=ctrl, ej1=e1, ej2=e2, ej3=e3, hallazgos=hall, pronostico=pron, agrupamiento=agr,
               resumen_por_dia=r.reset_index().to_dict("records"),
               perfil_horario={int(k): v for k, v in p.round(4).to_dict("index").items()})

    fig_promedios_dia(r)
    fig_perfil(p, e2["n_habil"], e2["n_fin"])
    fig_cajas(dd, e2["n_habil"], e2["n_fin"])
    fig_serie(dd)
    fig_pronostico(test, preds, pron["mejor"], "B. Promedio del mismo día de la semana")
    fig_grupos(cent, agr)
    fig_pitch(res)

    with open(SALIDA / "resultados.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)

    print("\n=== Ejercicio 1 ===", f"media={es(e1['media'], 4)} s={es(e1['desv'], 4)} | coincide: {e1['coincide']}")
    print("=== Ejercicio 2 ===", f"hábil={es(e2['media_habil'])} fin={es(e2['media_fin'])} dif={es(e2['rel'])} % | coincide: {e2['coincide']}")
    print("=== Ejercicio 3 ===", f"MAE={es(e3['mae'], 3)} RMSE={es(e3['rmse'], 3)} | coincide: {e3['coincide']}")
    print("=== Pronóstico ===", pron["mejor"], f"MAE={es(pron['mejor_mae'])}")
    print("=== Agrupamiento ===", f"k={agr['k']} silhouette={es(agr['silhouette_k'], 3)}")
    print("Verificaciones manuales vs software:", e1["coincide"], e2["coincide"], e3["coincide"])
    print("Listo. Resultados en:", SALIDA)


if __name__ == "__main__":
    main()

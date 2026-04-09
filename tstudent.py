import numpy as np
from scipy import stats

np.random.seed(42)
alpha = 0.05

def resultado(t, p, alpha=0.05):
    decision = "RECHAZAR H₀" if p < alpha else "No rechazar H₀"
    print(f"  t = {t:.4f} | p-valor = {p:.4f} → {decision}\n")

# ── Ejercicio 1: Una muestra vs μ₀ ──────────────────────────────
print("=== Ej 1: Tickets de soporte ===")
tiempos = np.random.normal(48, 8, 25)
t, p = stats.ttest_1samp(tiempos, 45)
print(f"  Media = {tiempos.mean():.2f} min")
resultado(t, p)

# ── Ejercicio 2: Dos muestras independientes ─────────────────────
print("=== Ej 2: Programas de gimnasio ===")
grupoA = np.random.normal(4.5, 1.2, 15)
grupoB = np.random.normal(6.8, 1.5, 15)
_, p_lev = stats.levene(grupoA, grupoB)
t, p = stats.ttest_ind(grupoA, grupoB, equal_var=(p_lev > 0.05))
print(f"  Media A = {grupoA.mean():.2f} | Media B = {grupoB.mean():.2f}")
resultado(t, p)

# ── Ejercicio 3: Muestras pareadas ──────────────────────────────
print("=== Ej 3: Dieta y colesterol ===")
antes = np.random.normal(210, 20, 20)
despues = antes - np.random.normal(12, 8, 20)
t, p = stats.ttest_rel(antes, despues)
print(f"  Reducción media = {(antes - despues).mean():.2f} mg/dL")
resultado(t, p/2)  # unilateral

# ── Ejercicio 4: Dos muestras (Welch) ───────────────────────────
print("=== Ej 4: Velocidad de reacción ===")
jovenes = np.random.normal(250, 30, 20)
mayores = np.random.normal(340, 45, 20)
t, p = stats.ttest_ind(jovenes, mayores, equal_var=False)
print(f"  Media jóvenes = {jovenes.mean():.1f} ms | Media mayores = {mayores.mean():.1f} ms")
resultado(t, p)

# ── Ejercicio 5: Una muestra, datos reales ──────────────────────
print("=== Ej 5: Sacos de café ===")
pesos = np.array([495,498,502,490,497,499,501,493,496,498,492,495,500,494,496])
t, p = stats.ttest_1samp(pesos, 500)
print(f"  Media = {pesos.mean():.2f} g")
resultado(t, p)

# ── Ejercicio 6: Dos muestras, datos reales ─────────────────────
print("=== Ej 6: Gasolina A vs B ===")
gasA = np.array([12.5, 13.2, 12.8, 14.0, 13.5, 12.9, 13.1])
gasB = np.array([14.2, 15.0, 14.8, 13.9, 15.5, 14.7, 15.1])
_, p_lev = stats.levene(gasA, gasB)
t, p = stats.ttest_ind(gasA, gasB, equal_var=(p_lev > 0.05))
print(f"  Media A = {gasA.mean():.3f} | Media B = {gasB.mean():.3f} km/L")
resultado(t, p)

# ── Ejercicio 7: Pareada, datos reales ──────────────────────────
print("=== Ej 7: Fertilizante ===")
antes   = np.array([15.2,16.0,14.8,15.5,17.1,16.4,15.9,16.2,15.0,15.7])
despues = np.array([15.4,16.1,14.9,15.6,17.0,16.5,16.0,16.3,15.2,15.8])
t, p = stats.ttest_rel(despues, antes)
print(f"  Diferencia media = {(despues - antes).mean():.3f} cm")
resultado(t, p/2)  # unilateral

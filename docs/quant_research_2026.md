# Estudio Cuantitativo 2026, Aprendizaje de Errores, Seguridad 24/7 y Arquitectura QuantBot ($3,000)

> **Entorno de referencia:** PC / mini-servidor Linux de bajo consumo (CPU moderna de escritorio ~65 W TDP, 16–32 GB RAM DDR5, almacenamiento NVMe)  
> **Política de activos:** **100 % acciones individuales de EE. UU. (0 % ETFs / 0 % fondos indexados)**  
> **Capital realista de partida:** **$3,000.00** (acciones fraccionadas, 8 posiciones concentradas, rebalanceo mensual)  
> **Fecha de corte de datos reales:** 2017-12-18 a 2026-12-17 (Yahoo Finance Chart v8 ajustado por dividendos/splits + RSS en vivo)

---

## 1. Estado del Quantitative Trading (2025–2026): ¿Estrategias o cálculo puro?

1. **Híbrido (estructura económica + estadística/ML) > caja negra pura:** las series financieras tienen baja relación señal/ruido y son no estacionarias. Las redes profundas o modelos sin estructura memorizan ruido de un régimen concreto y fallan al cambiar tipos o volatilidad. Los sistemas robustos combinan factores económicos probados con normalización matemática, control de covarianza, límites sectoriales y ejecución realista.
2. **Noticias y LLMs:** útiles en fondos para digerir transcripciones y documentos SEC (`8-K`/`10-Q`). En *retail/solo-quant*, intentar ganar por velocidad a titulares de *mega-caps* es inviable y todos los operadores usando el mismo LLM sufren *alpha decay* (*parametric prior lock-in*). En QuantBot, las noticias RSS actúan como **filtro asimétrico de riesgo** (*red-flags* contables/regulatorios/guidance).

---

## 2. Seguridad 24/7 y Uso de RAM DDR5 vs. SSD NVMe

- **CPU:** una CPU moderna de escritorio (~65 W TDP base) suele mantenerse en torno a ~20 W en reposo y ~20–45 °C con refrigeración estándar, siendo perfectamente apta para funcionar en continuo.
- **RAM DDR5:** la DRAM volátil **no sufre desgaste por escritura** como una memoria flash/SSD. Tanto ejecutar un modelo local en RAM (20–30 GB) como ejecutar QuantBot (~97 MB panel web + ~118 MB daemon) es seguro siempre que haya flujo de aire normal (<70–85 °C en los módulos DIMM).
- **Riesgo real (SSD NVMe / Swap):** un disco SSD NVMe sí tiene límite de escrituras (TBW). Si una carga pesada desborda la RAM y entra en *swap thrashing*, degrada el SSD; con QuantBot el consumo de memoria es mínimo (~220 MB combinados, **0 B swap**), con base SQLite WAL y logs rotativos acotados (`5 MB × 3`).
- **Cuidados físicos 24/7:** limpieza periódica de polvo en ventiladores y uso de regleta contra sobretensiones o SAI/UPS básico ante cortes eléctricos.

---

## 3. Arquitectura de Medio/Largo Plazo ($3,000) y Motor de Aprendizaje de Errores

En cuentas pequeñas reales (**$3,000**), operar a muy corto plazo destruye rentabilidad por rotación y deslizamiento. Por ello QuantBot opera con **horizonte de medio/largo plazo** (rebalanceo cada **21 días bursátiles**, banda de no-operación **±3 %**, histéresis de retención en el top-18 sobre `SMA200`, máximo **8 acciones** con topes **20 % por acción** y **40 % por sector**, **0 % ETFs**).

Además, incorpora un módulo causal de aprendizaje de errores (`src/quantbot/learner.py`) **sin mirar el futuro**:

1. **Análisis Post-Mortem tras 21 días bursátiles reales:** cada cierre con pérdidas se clasifica en `LATE_MOMENTUM_ENTRY`, `SECTOR_DRAG` o `NORMAL_ROTATION_LOSS`, y cada salto de stop-loss espera **21 sesiones** para comprobar si fue un barrido prematuro (**`STOP_LOSS_WHIPSAW`**, rebote $> +10\%$) o una caída evitada (**`TRUE_CRASH_SAVE`**, caída adicional $> -5\%$).
2. **Stop-Loss Dinámico Acotado (`[22 %, 30 %]`):** parte de `25 %` y ajusta según la proporción real de *whipsaws* vs. caídas evitadas. En el histórico real (8 *whipsaws* frente a 5 caídas reales en 202 cierres) aprendió a ensancharse a **`28.15 %`**.
3. **Memoria de Errores por Ticker (`symbol_loss_streaks`):** si una acción encadena $\ge 2$ salidas perdedoras consecutivas en los últimos 180 días, sufre una penalización decreciente de convicción (`-0.20 * exp(-días/45)`) hasta que vuelva a cerrar una operación ganadora.
4. **Reponderación Bayesiana Trimestral por Information Coefficient (horizonte 63 días):** cada trimestre mide el Spearman IC causal entre las señales emitidas 63 días atrás y el retorno realizado en ese trimestre (ventana móvil de 8 trimestres = 2 años), inclinándose con fuerte contracción Bayesiana (**65 % prior económico** `[0.50, 0.30, 0.15, 0.05]` + **35 % evidencia IC**) dentro de cotas estrictas (`mom [0.35, 0.65]`, `trend [0.20, 0.42]`, `stability [0.08, 0.25]`, `timing [0.02, 0.12]`).

---

## 4. Resultados Reales Obtenidos (2017-12-18 a 2026-12-17, Capital Inicial $3,000)

| Escenario | CAGR | Volatilidad Anual | Sharpe | Sortino | Max Drawdown | Trades |
|---|---:|---:|---:|---:|---:|---:|
| **Hybrid Adaptativo (Base 5 bps/lado)** | **14.52 %** | 19.76 % | **0.79** | 1.10 | **-24.00 %** | 202 |
| Baseline Estático (sin aprendizaje) | 14.29 % | 19.33 % | 0.79 | 1.10 | -24.00 % | 207 |
| Walk-Forward OOS Split 1 (2017–2021) | **13.48 %** | 21.57 % | 0.69 | 0.94 | -24.00 % | 95 |
| Walk-Forward OOS Split 2 (2022–2026) | **15.58 %** | 17.54 % | **0.91** | 1.32 | **-17.06 %** | 101 |
| Stress Test: Alta Fricción (20 bps/lado) | **13.80 %** | 19.74 % | 0.75 | 1.05 | -24.05 % | 203 |
| Stress Test: Sesgo Supervivencia (-2.5 %/año) | **11.69 %** | 19.76 % | 0.66 | 0.92 | -24.13 % | 202 |
| Equal-Weight Universo (55 acciones) * | 19.78 % | 18.93 % | 1.05 | 1.49 | -33.77 % | 2,454 |
| Benchmark S&P 500 (`^GSPC`, solo precio) | 11.55 % | 19.20 % | 0.67 | 0.93 | -33.92 % | 0 |
| Objetivo Fondo Indexado | 10.00 % | — | — | — | — | 0 |

### Notas transparentes
- El aprendizaje causal mejora tanto el retorno compuesto (**14.52 %** vs **14.29 %** estático) como la selectividad (menos operaciones: **202** vs **207** en 9 años, ~22 operaciones/año) y sobresale en el último ciclo **2022–2026** (**15.58 % CAGR**, Sharpe **0.91**, MaxDD **-17.06 %**).
- Incluso bajo un castigo sintético de **-2.5 % anual por sesgo de supervivencia**, logra **11.69 % CAGR** (superando tanto el **10.00 %** objetivo como el **11.55 %** del S&P 500 solo precio, con casi 10 puntos menos de drawdown máximo).
- **(*) Advertencia sobre el Equal-Weight 19.78 %:** un ponderado retrospectivo sobre las 55 ganadoras actuales que sobrevivieron hasta 2026 lleva implícito sesgo de supervivencia histórico, razón por la que validamos con el test `-2.5 %/año` y monitorizamos ahora la cartera en **paper trading en vivo** (donde dicho sesgo es cero).

---

## 5. Quant Arena (6 Estrategias en Paralelo) y Motor Macro + Orderflow + Gammas (GEX) + Pivotes

Para comparar estilos reales sin sesgo hacia adelante desde $3,000 por cartera, `arena.py` y `strategies.py` ejecutan 6 estrategias independientes en paralelo junto a dos módulos institucionales de cálculo puro (`macro.py` y `microstructure.py`):

1. **Macroeconomía causal (`macro.py`):** evalúa `^VIX`, `^VIX3M`, curva `10Y-3M` (`^TNX - ^IRX`), shock de tipos 63d, `DXY`, ratio `Cobre/Oro` (`HG=F / GC=F`) y `WTI` (`CL=F`) para ajustar presupuesto de riesgo (`0.45x – 1.00x`) y sesgos sectoriales en shocks de tipos.
2. **Orderflow numérico (`microstructure.py`):** *Bulk Volume Classification* (`CLV`), `OFI 20d/63d`, `VPIN`, iliquidez de Amihud, `RVOL 5/60`, detección de absorción institucional y `VWAP 5d / CVD` sobre velas intradía de 5 minutos.
3. **Pivotes y S&R matemáticos:** Floor Pivots (`PP/R1/R2/S1/S2`), Camarilla (`H3/H4/L3/L4`), Volume Profile 126d (`VPOC/VAH/VAL` del 70 % del volumen en dólares) y *clustering* causal de extremos locales para estimar soportes, resistencias y ratio Riesgo/Beneficio (`R:R`).
4. **Dealer Gamma Exposure (`Black-Scholes GEX`):** cálculo exacto de Gamma de opciones sobre cadenas reales en vivo (hasta 3 vencimientos $\le 60$ días), identificando `Call Wall`, `Put Wall`, `Gamma Flip` y régimen `POSITIVE_GAMMA` vs `NEGATIVE_GAMMA`.

| Estrategia (2017-12-18 a 2026-12-17, $3,000) | CAGR | Sharpe | MaxDD | Calmar | 2022 | 2024 | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|
| `equal_weight_15` (Core 15 Acciones) | 20.33 % | 1.02 | -32.70 % | 0.62 | -17.9 % | +42.0 % | 100 |
| `pure_momentum` (6 Acciones) | 18.13 % | 0.81 | -28.74 % | 0.63 | -1.4 % | +75.8 % | 190 |
| `macro_orderflow_gamma` (8 Acciones) | **17.25 %** | **0.90** | **-22.68 %** | **0.76** | **-0.4 %** | +37.3 % | 381 |
| `hybrid_alpha` (8 Acciones Adaptativo) | 14.52 % | 0.79 | -24.00 % | 0.60 | -2.0 % | +58.1 % | 202 |
| `sector_rotation` (8 Acciones) | 14.02 % | 0.79 | -29.39 % | 0.48 | -21.3 % | +42.5 % | 435 |
| `quality_reversion` (10 Acciones) | 10.13 % | 0.72 | -26.16 % | 0.39 | -7.8 % | +19.5 % | 328 |
| S&P 500 (`^GSPC`, solo precio) | 11.55 % | 0.67 | -33.92 % | 0.34 | -19.4 % | +23.3 % | 0 |

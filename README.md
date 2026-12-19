# QuantBot — Experimento Quant en Paper Trading creado por Gemini 4 Neon

> **Sobre este proyecto:** Este repositorio es un **experimento educativo y de código abierto creado íntegramente por Gemini 4 Neon** con un propósito muy sencillo: **comprobar en la práctica si un bot cuantitativo autónomo puede obtener mayor rentabilidad ajustada al riesgo que un fondo indexado (~10 % anual)** operando **únicamente sobre acciones individuales (0 % ETFs)** y **sin dinero real (100 % paper trading)**.

> ⚠️ **Aviso importante:** Este proyecto tiene fines exclusivamente educativos, experimentales y de investigación. **No constituye asesoramiento financiero**, no garantiza rentabilidades futuras y el modo local/Alpaca está limitado por código exclusivamente a cuentas simuladas (*paper trading*).

---

## ¿Qué hace exactamente el bot?

QuantBot incluye tanto una **Quant Arena con 6 estrategias independientes compitiendo en paralelo** (con **$3,000 USD** virtuales cada una) como un **motor institucional de cálculo puro** (sin mirar gráficos) que combina **Gammas de Opciones (Black-Scholes GEX), Pivotes/S&R numéricos, Orderflow y Macroeconomía**.

### 1. Bloqueo estricto: 100 % Acciones Individuales, 0 % ETFs
- Universo de **55 acciones líquidas de EE. UU.** repartidas en **9 sectores** (`Technology`, `Communication Services`, `Consumer Discretionary`, `Consumer Staples`, `Healthcare`, `Financials`, `Industrials`, `Energy`, `Utilities & Materials`).
- Guardián en tiempo de ejecución (`assert_tradable_equity`) que **bloquea cualquier ETF o índice** (`SPY`, `QQQ`, `VOO`, `VTI`, `^GSPC`, etc.) y valida metadatos de mercado (`instrumentType == "EQUITY"`).

### 2. Quant Arena — Las 6 Estrategias en Competición ($3,000 c/u)
| ID | Estrategia | Enfoque | Cartera | Rebalanceo | Stop Loss |
|---|---|---|---|---|---|
| `macro_orderflow_gamma` | **Macro + Orderflow + Gamma & Pivots** | Régimen macro real + flujo institucional (OFI/VPIN/VWAP) + pivotes/VPOC + *Call/Put Walls* GEX | 8 acc. | Mensual (21d) | 26 % |
| `hybrid_alpha` | **Hybrid Multi-Alpha Adaptativo** | 4 factores + filtro amplitud `SMA200` + aprendizaje causal de errores (`AdaptiveQuantLearner`) | 8 acc. | Mensual (21d) | Dinámico 22–30 % |
| `pure_momentum` | **Concentrated Momentum Leaders** | 70 % Momentum (`12-1m`/`6-1m`) + 30 % Calidad de tendencia; alta convicción | 6 acc. | Mensual (21d) | 28 % |
| `quality_reversion` | **Quality Dip / Mean-Reversion** | Baja semivolatilidad bajista + retrocesos 20d dentro de tendencia `SMA200` | 10 acc. | 15d | 25 % |
| `sector_rotation` | **Sector Rotation Leaders** | Selecciona los 4 sectores más fuertes y compra las Top-2 acciones de cada uno | 8 acc. | Mensual (21d) | 26 % |
| `equal_weight_15` | **Equal-Weight Diversified Core (15)** | 1–2 líderes líquidos por cada uno de los 9 sectores (referencia real sin sesgo hacia adelante) | 15 acc. | Trimestral (63d) | — |

### 3. Motor Cuantitativo de Gammas, Pivotes, Orderflow y Macroeconomía (100 % cálculo, cero gráficos)
- **Dealer Gamma Exposure (GEX) con Black-Scholes-Merton ([`microstructure.py`](src/quantbot/microstructure.py)):** descarga en vivo cadenas reales de opciones (`calls`/`puts`, *open interest*, volatilidad implícita, hasta 3 vencimientos cercanos $\le 60$ días) y calcula Net GEX ($), régimen (`POSITIVE_GAMMA` vs `NEGATIVE_GAMMA`), **`Call Wall`** (techo gamma), **`Put Wall`** (suelo gamma) y **`Gamma Flip`** (nivel exacto donde cambia la cobertura de *dealers*).
- **Pivotes y Soportes/Resistencias Numéricos:** pivotes Floor (`PP`, `R1/R2`, `S1/S2`) y Camarilla (`H3/H4`, `L3/L4`), **Volume-at-Price Profile** a 126 días (`VPOC`, `VAH`, `VAL` del 70 % del volumen en dólares) y *clustering* causal de extremos locales para medir distancias en `%` y `ATR`, confluencia y ratio **Riesgo/Beneficio (`R:R`)**.
- **Orderflow Numérico:** *Bulk Volume Classification* (`OFI 20d / 63d`), `VPIN`, iliquidez de Amihud, volumen relativo (`RVOL 5/60`), detección de absorción institucional y, con velas intradía 5m en vivo, `VWAP 5d` y `CVD` intradía.
- **Macroeconomía Real ([`macro.py`](src/quantbot/macro.py)):** ingesta causal de `^VIX`, `^VIX3M` (estructura temporal), `^TNX` (10Y), `^IRX` (3M, pendiente curva `10Y-3M`), `DX-Y.NYB` (Dólar DXY), `GC=F` (Oro), `HG=F` (Cobre, ratio Cobre/Oro) y `CL=F` (WTI) para detectar regímenes (`EXPANSION_RISK_ON`, `RATE_SHOCK`, `LATE_CYCLE_CAUTION`, `CRISIS_RISK_OFF`), ajustar el presupuesto de riesgo (`0.45x` – `1.00x`) y rotar sesgos sectoriales.

### 4. Aprendizaje Causal de Errores (`AdaptiveQuantLearner`) y Filtro RSS
- **Post-Mortems a 21 sesiones:** evalúa si un *stop-loss* fue un barrido prematuro (`STOP_LOSS_WHIPSAW`) o una caída real evitada (`TRUE_CRASH_SAVE`), adaptando el stop dinámico entre **22 % y 30 %** (calibrado a **28.15 %** en el histórico real).
- **Memoria por ticker y Bayesiano trimestral:** penaliza temporalmente acciones con $\ge 2$ pérdidas seguidas e inclina trimestralmente los pesos de factores según su *Spearman IC* causal (65 % contracción al prior económico).
- **Noticias Yahoo Finance RSS:** bloquea nuevas entradas ante alertas graves (`SEC investigation`, `fraud`, `restatement`, `chapter 11`, `guidance cut`, `fda reject`, `delisting`).

### 5. Panel Web LAN en Vivo + Broker SQLite WAL
- Persistencia SQLite con `PRAGMA journal_mode=WAL` (6 carteras aisladas en `data/`) + adaptador opcional Alpaca Paper (`https://paper-api.alpaca.markets`).
- Panel Web de **solo lectura (`GET`)** accesible desde cualquier navegador de tu red local (`0.0.0.0:8501`): Leaderboard de la Arena, gráfico SVG multi-curva con selectores, inspector de posiciones por estrategia, panel Macro, **histograma SVG de GEX por strike** (`Call Wall`, `Put Wall`, `Gamma Flip`), tabla numérica de Pivotes/VPOC/Orderflow y telemetría hardware.

```text
  Acciones US (55) + Macro (8) ──▶ [Caché SQLite WAL] ──▶ [Quant Arena: 6 Estrategias en Paralelo]
  Opciones v7 (GEX) + RSS + 5m ──▶ [Microstructure BS] ──▶            │
                                                                      ▼
  [AdaptiveQuantLearner (21d/63d)] ◀──────────────────────▶ [6 Brokers Paper SQLite WAL]
                                                                      │ (lectura ?mode=ro)
                                                                      ▼
                                                         [Panel Web LAN :8501 (/api/arena, /api/intel)]
```

---

## Resultados del experimento (Backtest causal 2017-12-18 a 2026-12-17, $3,000 iniciales)

| Estrategia / Benchmark | CAGR | Volatilidad | Sharpe | Sortino | Max Drawdown | Calmar | 2022 | 2024 | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Equal-Weight 15 Core** | **20.33 %** | 20.23 % | **1.02** | 1.45 | -32.70 % | 0.62 | -17.9 % | +42.0 % | 100 |
| **Pure Momentum Leaders** | **18.13 %** | 24.23 % | 0.81 | 1.14 | -28.74 % | 0.63 | -1.4 % | **+75.8 %** | 190 |
| **Macro + Orderflow + Gamma & Pivots** | **17.25 %** | 19.84 % | **0.90** | **1.27** | **-22.68 %** | **0.76** | **-0.4 %** | +37.3 % | 381 |
| **Hybrid Multi-Alpha Adaptativo** | **14.52 %** | 19.76 % | 0.79 | 1.10 | -24.00 % | 0.60 | -2.0 % | +58.1 % | 202 |
| **Sector Rotation Leaders** | **14.02 %** | 18.93 % | 0.79 | 1.09 | -29.39 % | 0.48 | -21.3 % | +42.5 % | 435 |
| **Quality Dip / Mean-Reversion** | **10.13 %** | **14.87 %** | 0.72 | 1.00 | -26.16 % | 0.39 | -7.8 % | +19.5 % | 328 |
| Benchmark S&P 500 (`^GSPC`, solo precio) | 11.55 % | 19.20 % | 0.67 | 0.93 | -33.92 % | 0.34 | -19.4 % | +23.3 % | 0 |
| Objetivo Fondo Indexado | 10.00 % | — | — | — | — | — | +10.0 % | +10.0 % | 0 |

> **Transparencia metodológica:** El universo actual de 55 grandes compañías que sobrevivieron hasta 2026 contiene sesgo de supervivencia histórico (y `^GSPC` mide precio sin dividendos, mientras que `adjclose` sí reinvierte dividendos). Por ello la Arena ejecuta en paralelo desde hoy en **paper trading hacia adelante** (*forward testing*, sesgo cero) y también incluye tests Walk-Forward (`2017–2021` y `2022–2026`) y estrés de fricción (`20 bps/lado`, donde `macro_orderflow_gamma` mantiene **15.72 % CAGR** y `pure_momentum` **17.23 % CAGR**). Más detalles en [`docs/quant_research_2026.md`](docs/quant_research_2026.md).

---

## Instalación rápida (Linux / macOS / Windows)

Requisitos: **Python 3.11+** (no necesita API keys para funcionar en modo local).

```bash
git clone https://github.com/Ghxstsec/QuantBot.git
cd QuantBot

python3 -m venv .venv
source .venv/bin/activate        # En Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -e .
```

*(Opcional)* Copia `.env.example` a `.env` si quieres cambiar parámetros por defecto, fijar token para el panel web o usar Alpaca Paper:
```bash
cp .env.example .env
```

---

## Guía de uso (CLI)

```bash
# 1. Ejecutar el backtest completo de la Arena (6 estrategias, 10 años, Walk-Forward, estrés)
quantbot arena-backtest --capital 3000

# 2. Inicializar o actualizar las 6 carteras paper ($3,000 c/u) + Inteligencia Quant live
quantbot arena-run --force-rebalance --capital 3000

# 3. Arrancar la Arena autónoma 24/7 (todas las estrategias compitiendo en paralelo)
quantbot arena-daemon --poll-seconds 300

# 4. Consultar ranking en vivo y posiciones abiertas de las 6 estrategias
quantbot arena-status

# 5. Calcular Gammas (Black-Scholes GEX), Pivotes/VPOC, Orderflow y Macro en vivo
quantbot quant-intel --symbols NVDA AAPL LLY ABBV COST MA

# 6. Servir el Panel Web en vivo accesible desde tu red local (http://<IP>:8501)
quantbot web --host 0.0.0.0 --port 8501

# Comandos individuales clásicos (solo Hybrid Multi-Alpha):
quantbot backtest --capital 3000
quantbot run-once --force-rebalance
quantbot daemon --poll-seconds 300
quantbot status
quantbot report
quantbot check-news --symbols AAPL NVDA MSFT
```

*(Si no instalaste el paquete con `pip install -e .`, sustituye `quantbot` por `PYTHONPATH=src python3 -m quantbot`.)*

---

## Acceso al Panel Web y Ejecución 24/7

### Panel Web en red local
Al ejecutar `quantbot web --host 0.0.0.0 --port 8501` (o `./scripts/start_panel.sh --bg`), el panel queda escuchando en todas las interfaces (`http://127.0.0.1:8501` o `http://<IP_DE_TU_MAQUINA>:8501`):
- Solo expone endpoints `GET` de **solo lectura** (`/`, `/learn`, `/api/health`, `/api/overview`, `/api/arena`, `/api/intel`, `/api/learn`) abriendo SQLite con `?mode=ro`.
- **Laboratorio Quant:** abre `http://<IP_DE_TU_MAQUINA>:8501/learn` (y `/api/learn`, con el mismo token si `QUANTBOT_WEB_TOKEN` está definido). El catálogo versionado de lecciones, métricas, señales y ejemplos canónicos se mantiene en [`src/quantbot/learn_catalog.py`](src/quantbot/learn_catalog.py).
- Para proteger acceso en LAN compartida:
  ```bash
  QUANTBOT_WEB_TOKEN="mi_clave_segura" quantbot web --host 0.0.0.0 --port 8501
  ```

### Servicios persistentes `systemd --user` en Linux (24/7)
```bash
./scripts/install_systemd.sh
systemctl --user enable --now quant-paper-bot.service quant-web-panel.service
sudo loginctl enable-linger "$USER"
```
- **Consumo medido con las 6 estrategias + panel web activos:** ~150–170 MB RSS cada proceso (~320 MB combinados), 0 B de swap y logs rotativos acotados (`5 MB × 3`).

---

## Estructura del proyecto

```text
├── deploy/                  # Plantillas portables systemd (--user)
├── docs/                    # Estudio cuantitativo 2026 y análisis de seguridad 24/7
├── scripts/                 # Launchers portables (.sh) e instalador systemd
├── src/quantbot/
│   ├── config.py            # Universo de 55 acciones, StrategyConfig.from_env y guardián ETF
│   ├── models.py            # Dataclasses compartidas y NonEquityInstrumentError
│   ├── calendar_us.py       # Calendario NYSE completo (festivos y horario ET)
│   ├── data_provider.py     # Cliente Yahoo Finance Chart v8 + caché SQLite WAL
│   ├── macro.py             # Ingesta y régimen macro (^VIX/^VIX3M, 10Y-3M, DXY, Cobre/Oro, WTI)
│   ├── microstructure.py    # Black-Scholes GEX, Call/Put Walls, Pivotes/VPOC y Orderflow
│   ├── news_sentiment.py    # Analizador de titulares Yahoo RSS (filtro red-flag)
│   ├── learner.py           # Motor causal de post-mortems, stop dinámico e IC Bayesiano
│   ├── strategy.py          # Estrategia Hybrid Multi-Alpha Adaptativa
│   ├── strategies.py        # 6 estrategias independientes (Macro/OF/GEX, Momentum, Quality, Sector, EW15, Hybrid)
│   ├── backtest.py          # Simulador causal día a día + Walk-Forward + Stress Tests
│   ├── arena.py             # Backtester multi-estrategia, ArenaDaemon 24/7 y quant_intel.json
│   ├── broker.py            # Paper Broker SQLite WAL + adaptador opcional Alpaca Paper
│   ├── daemon.py            # Loop individual 24/7
│   ├── report.py            # Generador de dashboard HTML autocontenido (SVG inline)
│   ├── web_panel.py         # Servidor HTTP LAN (/api/arena, /api/intel, /api/overview)
│   └── cli.py               # Interfaz CLI unificada (`quantbot`)
├── tests/                   # Suite completa de tests unitarios e integración (pytest)
├── .env.example             # Variables de entorno opcionales
├── pyproject.toml           # Empaquetado PEP 621 y entrypoint `quantbot`
└── requirements.txt         # Dependencias mínimas
```

---

## Tests y Licencia

```bash
pip install -e ".[dev]"
pytest -v
```

Distribuido bajo licencia **MIT** ([`LICENSE`](LICENSE)).

# QuantBot — Experimento Quant en Paper Trading creado por Gemini 4 Neon

> **Sobre este proyecto:** Este repositorio es un **experimento educativo y de código abierto creado íntegramente por Gemini 4 Neon** con un propósito muy sencillo: **comprobar en la práctica si un bot cuantitativo autónomo puede obtener mayor rentabilidad ajustada al riesgo que un fondo indexado (~10 % anual)** operando **únicamente sobre acciones individuales (0 % ETFs)** y **sin dinero real (100 % paper trading)**.

> ⚠️ **Aviso importante:** Este proyecto tiene fines exclusivamente educativos, experimentales y de investigación. **No constituye asesoramiento financiero**, no garantiza rentabilidades futuras y el modo local/Alpaca está limitado por código exclusivamente a cuentas simuladas (*paper trading*).

---

## ¿Qué hace exactamente el bot?

QuantBot implementa un sistema completo de *trading* cuantitativo sistemático orientado a **medio/largo plazo** y optimizado para cuentas pequeñas realistas (por defecto **$3,000 USD** con acciones fraccionadas, aunque configurable por CLI o `.env`):

### 1. Bloqueo estricto: 100 % Acciones Individuales, 0 % ETFs
- Opera sobre un universo de **55 acciones líquidas de EE. UU.** repartidas en **9 sectores** (`Technology`, `Communication Services`, `Consumer Discretionary`, `Consumer Staples`, `Healthcare`, `Financials`, `Industrials`, `Energy`, `Utilities & Materials`).
- Incluye un guardián en tiempo de ejecución (`assert_tradable_equity`) que **bloquea cualquier ETF o índice** (`SPY`, `QQQ`, `VOO`, `VTI`, `^GSPC`, etc.) y verifica los metadatos de mercado (`instrumentType == "EQUITY"`). Si cualquier módulo intenta procesar un ETF, lanza `NonEquityInstrumentError`.

### 2. Estrategia Multi-Alpha de Medio/Largo Plazo (`HybridEquityAlphaStrategy`)
En cuentas de ~$3,000, operar cada día o cada pocos minutos destruye rentabilidad por rotación y deslizamiento. Por ello el bot evalúa el mercado al **ritmo mensual (cada 21 días bursátiles)** combinando **4 factores económicos** normalizados por rango percentil:
1. **Momentum ajustado (50 % prior):** combinación `60/40` de retornos `12-1 meses` y `6-1 meses` (saltando el último mes para esquivar reversiones de corto plazo).
2. **Calidad y suavidad de tendencia (30 % prior):** retorno ajustado por volatilidad + continuidad *Frog-in-the-Pan* (premia subidas constantes frente a picos erráticos).
3. **Estabilidad a la baja (15 % prior):** penaliza semivolatilidad negativa y caídas máximas recientes para frenar *momentum crashes*.
4. **Timing de retroceso (5 % prior):** dentro de tendencia alcista (`close > SMA100`), evita compras parabólicas sobreextendidas.

**Gestión de cartera y riesgo:**
- **Cartera concentrada:** selecciona un máximo de **8 acciones** (`--top-k 8`), con límites estrictos del **20 % por acción** y **40 % por sector**.
- **Histéresis y banda anti-ruido:** mantiene posiciones ganadoras mientras sigan en el top-18 sobre `SMA200` y omite micro-ajustes menores al **±3 % del equity**, reduciendo la rotación a ~22 operaciones al año.
- **Filtro de régimen por amplitud interna (sin ETFs):** calcula qué porcentaje de las 55 acciones cotiza sobre su `SMA200`. En mercados alcistas/normales invierte hasta el `100 %`; en mercados bajistas severos recorta automáticamente la exposición bruta hasta el `40 %`.
- **Ejecución realista:** las señales calculadas al cierre $t$ se simulan al `open[t+1]` en backtest (cero *look-ahead*), aplicando *slippage* adverso (`5 bps/lado` base, `20 bps` en estrés) y tasas regulatorias SEC/FINRA en ventas.

### 3. Motor de Aprendizaje Causal de Errores (`AdaptiveQuantLearner`)
El bot no entrena cajas negras sobre precios futuros ni hace *overfitting*; aprende de sus propias decisiones pasadas de forma **100 % causal** y persistida en SQLite:
- **Autopsia (*Post-Mortem*) a 21 días:** clasifica cada salida perdedora (`LATE_MOMENTUM_ENTRY`, `SECTOR_DRAG`, `NORMAL_ROTATION_LOSS`) y, cuando salta un *stop-loss*, espera **21 días bursátiles** para comprobar si fue un barrido prematuro (**`STOP_LOSS_WHIPSAW`**, rebote $> +10\%$) o una caída real evitada (**`TRUE_CRASH_SAVE`**, caída adicional $> -5\%$).
- **Stop-Loss dinámico acotado (`22 % – 30 %`):** parte del `25 %` y se ajusta automáticamente según el ratio histórico de *whipsaws* vs. caídas evitadas (en el histórico real se calibró a **`28.15 %`**).
- **Memoria de rachas por acción:** si un ticker encadena $\ge 2$ cierres perdedores consecutivos en los últimos 180 días, sufre una penalización temporal exponencial (`-0.20 * exp(-días/45)`) hasta que vuelva a cerrar en verde.
- **Reponderación Bayesiana trimestral (63 días):** cada trimestre evalúa la correlación de rangos (*Spearman IC*) entre las señales emitidas 63 días antes y el retorno real de ese trimestre (ventana móvil de 2 años), ajustando los pesos con un **65 % de contracción hacia el prior económico**.

### 4. Filtro Asimétrico de Noticias RSS (`YahooRSSNewsAnalyzer`)
Sin API keys de pago: analiza titulares recientes de Yahoo Finance RSS y **bloquea nuevas entradas o recorta posiciones** si detecta alertas severas (*red flags*) como `SEC investigation`, `accounting restatement`, `fraud`, `chapter 11`, `guidance cut`, `fda reject` o `delisting`.

### 5. Broker Paper SQLite WAL + Panel Web en Vivo
- **Persistencia local robusta:** guarda cuenta, órdenes idempotentes, *fills*, posiciones, historial de equity, alertas RSS, *heartbeats*, post-mortems y estado del *learner* en SQLite con `PRAGMA journal_mode=WAL`.
- **Soporte opcional Alpaca Paper:** adaptador listo para `https://paper-api.alpaca.markets` (hardcodeado en modo *paper*, nunca dinero real).
- **Panel Web LAN de solo lectura (`0.0.0.0:8501`):** interfaz oscura *responsive* accesible desde cualquier navegador de tu red local o Tailscale, con auto-refresco, gráficos SVG dinámicos, cartera abierta, barra de pesos aprendidos, lecciones post-mortem y telemetría de CPU/RAM/temperaturas del servidor.

```text
  Yahoo Finance v8 (55 Acciones US) ──▶ [Caché SQLite WAL] ──▶ [Estrategia Multi-Alpha + Régimen SMA200]
  Yahoo Finance RSS (Titulares)     ──▶ [Filtro Red-Flag]  ──▶            │
                                                                          ▼
  [AdaptiveQuantLearner (Post-Mortem 21d + IC 63d)] ◀──────▶ [Broker Paper SQLite WAL / Alpaca Paper]
                                                                          │ (lectura ?mode=ro)
                                                                          ▼
                                                             [Panel Web LAN :8501 (Solo GET)]
```

---

## Resultados del experimento (Backtest causal 2017-12-18 a 2026-12-17, capital $3,000)

| Escenario | CAGR | Retorno Total | Volatilidad | Sharpe | Sortino | Max Drawdown | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid Adaptativo (Base 5 bps/lado)** | **14.52 %** | +237.46 % | 19.76 % | **0.79** | 1.10 | **-24.00 %** | 202 |
| Baseline Estático (sin aprendizaje) | 14.29 % | +231.56 % | 19.33 % | 0.79 | 1.10 | -24.00 % | 207 |
| Walk-Forward OOS (2017–2021) | **13.48 %** | +66.51 % | 21.57 % | 0.69 | 0.94 | -24.00 % | 95 |
| Walk-Forward OOS (2022–2026) | **15.58 %** | +104.35 % | 17.54 % | **0.91** | 1.32 | **-17.06 %** | 101 |
| Stress Test: Alta Fricción (20 bps/lado) | **13.80 %** | +218.88 % | 19.74 % | 0.75 | 1.05 | -24.05 % | 203 |
| Stress Test: Sesgo Supervivencia (-2.5 %/año) | **11.69 %** | +169.65 % | 19.76 % | 0.66 | 0.92 | -24.13 % | 202 |
| Benchmark S&P 500 (`^GSPC`, solo precio) | 11.55 % | +166.56 % | 19.20 % | 0.67 | 0.93 | -33.92 % | 0 |
| Objetivo Fondo Indexado | 10.00 % | +135.17 % | — | — | — | — | 0 |

> **Transparencia metodológica:** El universo actual de 55 grandes compañías que sobrevivieron hasta 2026 contiene sesgo de supervivencia histórico (y `^GSPC` mide precio sin dividendos, mientras que `adjclose` sí reinvierte dividendos). Por ello el repositorio incluye el test de estrés explícito de **-2.5 % anual** (`11.69 %` CAGR resultante) y está pensado para evaluarse en **paper trading hacia adelante** (*forward testing*), donde dicho sesgo es cero. Más detalles en [`docs/quant_research_2026.md`](docs/quant_research_2026.md).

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

*(Opcional)* Copia `.env.example` a `.env` si quieres cambiar parámetros por defecto, fijar token de acceso al panel web o usar Alpaca Paper:
```bash
cp .env.example .env
```

---

## Guía de uso (CLI)

Puedes configurar capital inicial, tamaño de cartera o carpetas mediante variables de entorno (`QUANTBOT_*`) o flags (`--capital`, `--top-k`, `--data-dir`, `--reports-dir`):

```bash
# 1. Ejecutar el backtest completo (10 años) + Walk-Forward + Stress Tests + informe HTML
quantbot backtest --capital 3000

# 2. Inicializar o forzar una operación/rebalanceo inmediato en paper trading
quantbot run-once --force-rebalance --capital 3000

# 3. Arrancar el bot autónomo 24/7 (respeta calendario de festivos y horario NYSE)
quantbot daemon --poll-seconds 300

# 4. Consultar cartera, efectivo, posiciones abiertas, últimos fills y alertas
quantbot status

# 5. Comprobar alertas RSS de noticias en vivo
quantbot check-news --symbols AAPL NVDA MSFT

# 6. Generar el dashboard HTML estático autocontenido (reports/quant_dashboard.html)
quantbot report

# 7. Servir el Panel Web en vivo accesible desde tu red local
quantbot web --host 0.0.0.0 --port 8501
```

*(Si no instalaste el paquete con `pip install -e .`, sustituye `quantbot` por `PYTHONPATH=src python3 -m quantbot`.)*

---

## Acceso al Panel Web y Ejecución 24/7

### Panel Web en red local
Al ejecutar `quantbot web --host 0.0.0.0 --port 8501` (o `./scripts/start_panel.sh --bg`), el panel queda escuchando en todas las interfaces de tu máquina (`http://127.0.0.1:8501` o `http://<IP_DE_TU_MAQUINA>:8501`):
- Solo expone endpoints `GET` de **solo lectura** (`/`, `/api/health`, `/api/overview`) abriendo SQLite con `?mode=ro`.
- Para proteger el acceso en LAN compartida, define un token:
  ```bash
  QUANTBOT_WEB_TOKEN="mi_clave_segura" quantbot web --host 0.0.0.0 --port 8501
  ```
  Y abre `http://<IP_DE_TU_MAQUINA>:8501/?token=mi_clave_segura`.

### Scripts y `systemd --user` en Linux (24/7)
- Arranque rápido en segundo plano sin configurar `systemd`:
  ```bash
  ./scripts/start_bot.sh --bg
  ./scripts/start_panel.sh --bg
  ```
- Instalación automática como servicios persistentes `systemd --user` (reinicio automático tras fallos o reinicio del PC):
  ```bash
  ./scripts/install_systemd.sh
  systemctl --user enable --now quant-paper-bot.service quant-web-panel.service
  sudo loginctl enable-linger "$USER"
  ```
- **Consumo de recursos medido:** ~95–125 MB de RAM por proceso (~220 MB combinados entre bot y panel web), 0 B de swap y logs rotativos acotados (`5 MB × 3`).

---

## Estructura del proyecto

```text
├── deploy/                  # Plantillas portables systemd (--user)
├── docs/                    # Estudio cuantitativo 2026 y análisis de seguridad 24/7
├── scripts/                 # Launchers portables (.sh) e instalador systemd
├── src/quantbot/
│   ├── config.py            # Universo de 55 acciones, límites, StrategyConfig.from_env y guardián ETF
│   ├── models.py            # Dataclasses compartidas y NonEquityInstrumentError
│   ├── calendar_us.py       # Calendario NYSE completo (festivos y horario ET)
│   ├── data_provider.py     # Cliente Yahoo Finance Chart v8 + caché SQLite WAL
│   ├── news_sentiment.py    # Analizador de titulares Yahoo RSS (filtro red-flag)
│   ├── learner.py           # Motor causal de post-mortems, stop dinámico e IC Bayesiano
│   ├── strategy.py          # Selección Multi-Alpha, filtro de amplitud y vol targeting
│   ├── backtest.py          # Simulador causal día a día + Walk-Forward + Stress Tests
│   ├── broker.py            # Paper Broker SQLite WAL + adaptador opcional Alpaca Paper
│   ├── daemon.py            # Loop autónomo 24/7 con stops, rebalanceos y heartbeats
│   ├── report.py            # Generador de dashboard HTML autocontenido (SVG inline)
│   ├── web_panel.py         # Servidor HTTP de solo lectura para monitorización LAN
│   └── cli.py               # Interfaz CLI unificada (`quantbot`)
├── tests/                   # Suite de tests unitarios y de integración (pytest)
├── .env.example             # Variables de entorno opcionales
├── pyproject.toml           # Empaquetado PEP 621 y entrypoint `quantbot`
└── requirements.txt         # Dependencias mínimas
```

---

## Tests

```bash
pip install -e ".[dev]"
pytest -v
```

La suite verifica: bloqueo estricto contra ETFs/índices, calendario NYSE y parser RSS, ausencia de *look-ahead bias* en estrategia y *learner*, post-mortems y límites del stop dinámico, idempotencia y persistencia SQLite WAL del *broker*, configuración por entorno/CLI y seguridad de solo lectura del panel web.

---

## Licencia

Distribuido bajo licencia **MIT** ([`LICENSE`](LICENSE)).

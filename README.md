# AI Bias Mitigation in Legal Systems: A Dual-Level Human-in-the-Loop & Blockchain Architecture

An end-to-end prototype designed to prevent algorithmic and human bias in criminal justice risk assessments, ensure judicial transparency through immutable blockchain records, and hold both AI models and human judges accountable.

**Live demo:** [https://fairai-legal-system.streamlit.app/](https://fairai-legal-system.streamlit.app/)

---

## 🏛️ System Architecture & Workflow

The framework operates in **6 sequential stages** featuring **two independent Human-in-the-Loop (HITL) checkpoints**:

```mermaid
flowchart TD
    A["Accused Details (Demographics + Criminal Merits)"] --> B["Stage 1: AI Criminal Risk Model (Historical Baseline)"]
    B --> C["Stage 2: SHAP (XAI) Factor Attribution"]
    C --> D["Counterfactual Debiasing (Neutralize Protected Attributes)"]
    D --> E{"Stage 3: Calculate Bias Gap Δ"}
    E -- "Δ < Threshold (Low AI Bias)" --> F1["Fast-Track Pass to Judge"]
    E -- "Δ ≥ Threshold (High AI Bias)" --> F2["🚨 Mandatory Human Scrutiny Alert"]
    F1 --> G["HITL-1: Human Judge Review (Accept or Override with Written Legal Rationale)"]
    F2 --> G
    G --> H["Stage 4: Cryptographic Blockchain Ledger (SHA-256 Proof-of-Work)"]
    H --> I["Stage 5: AI Judicial Trend & Disparity Analyzer"]
    I --> J{"Systematic Disparity / Disparate Impact < 0.80?"}
    J -- Yes --> K["HITL-2: 🚨 Automated Audit Alert to Judicial Oversight Board (Human)"]
    J -- No --> L["✅ Equitable Compliance Clearance"]
```

---

## 🔑 Key Components & Implementation

### 1. AI Criminal Risk Scoring (`model.py`)
- Emulates real-world recidivism models (e.g., COMPAS) trained on historical court datasets.
- Distinguishes between:
  - **Legitimate Legal Merits:** Prior felonies, misdemeanors, offense severity (1-10), age at arrest, bail flight history, and community ties.
  - **Protected Demographic Attributes:** Race/caste, income bracket, and gender.
- Unmitigated historical models harbor implicit societal bias, artificially elevating risk scores for marginalized and economically disadvantaged defendants.

### 2. SHAP (XAI) & Counterfactual Debiasing (`xai_shap.py`)
- **Shapley Value Attribution:** Calculates the exact marginal point contribution of each feature $\phi_i$ relative to the neutral population baseline.
- **Factor Isolation:** Explicitly separates legal criminal merits from protected demographic attributes.
- **Counterfactual Intervention:** Constructs a counterfactual profile where sensitive factors (race/caste, income, gender) are set to neutral baseline levels while holding the accused's criminal record constant.
- **Debiased Score & Verdict:** Re-evaluates model on the counterfactual profile to generate an equitable AI recommendation.

### 3. Bias Gap & Level-1 Human-in-the-Loop Judge Review (`legal_system.py`)
- **Bias Gap Metric ($\Delta$):**
  $$\Delta = |S_{\text{original}} - S_{\text{debiased}}|$$
- **Triage Protocols:**
  - **$\Delta < 5.0$ (Low Bias Pass):** Eligible for judicial fast-tracking with standard review.
  - **$\Delta \ge 5.0$ (High Bias Alert):** High demographic bias warning. Mandatory in-depth human review.
  - The threshold is 5.0 for COMPAS-fitted weights (race effect ~5.9 pts) and 10.0 for the hand-coded fallback (race effect 18 pts); it is chosen automatically.
- **Judge's Prerogative:** The presiding human judge can **Accept** the debiased recommendation or **Override** it.
- **Due Process Requirement:** The judge *must* submit substantive written judicial reasoning explaining their rationale, preventing unexamined rubber-stamping.

### 4. Cryptographic Blockchain Ledger (`blockchain.py`)
- Immutable SHA-256 proof-of-work blockchain ledger recording:
  - Case ID, anonymized accused profile, legal merits.
  - Raw AI risk score, debiased score, bias gap, and SHAP attribution summary.
  - Presiding Judge ID, Judge's decision (Accepted/Overridden), and final verdict.
  - Written judicial legal reasoning, timestamp, block hash, and previous hash link.
- **Anti-Tampering:** Any post-hoc alteration immediately invalidates cryptographic hash links, preventing reputational whitewashing or surreptitious alterations.

### 5 & 6. AI Judicial Trend Analysis & Level-2 Oversight Board (`judicial_monitor.py`)
- **Audit Scope:** Scans all verdicts committed to the blockchain for each judge.
- **Disparate Impact Ratio (DIR / EEOC 80% Rule):**
  $$\text{DIR} = \frac{P(\text{Favorable Disposition} \mid \text{Marginalized})}{P(\text{Favorable Disposition} \mid \text{General})}$$
- **Discretionary Override Auditing:** Tracks whether a judge selectively overrides AI leniency to penalize marginalized groups or overrides AI severity to favor affluent defendants.
- **Judicial Oversight Board (Human):** Automatically compiles audit dossiers with Fisher exact / $\chi^2$ statistical tests and alerts the board when judges exhibit systematic bias.

---

## 🚀 Quickstart & Usage

### 1. Run the End-to-End CLI Walkthrough
Executes all 6 pipeline stages in terminal mode with full outputs:
```bash
python3 run_cli_demo.py
```

### 2. Launch the Interactive Web Dashboard
Run the Streamlit application for interactive graphical exploration:
```bash
streamlit run app.py
```
*Accessible locally at: `http://localhost:8501`*

The web interface includes:
1. **Accused Assessment & SHAP Debiasing:** Interactive parameter tuning, real-time SHAP waterfall charts, and counterfactual scoring.
2. **Judicial Bench (HITL-1):** Live judicial adjudication form with override options and mandatory reasoning logging.
3. **Blockchain Ledger Explorer:** Full block inspector with live cryptographic tamper detection demonstration.
4. **Judicial Oversight Board (HITL-2):** Disparity metrics, Four-Fifths compliance audits, and judicial bias dossiers.

### 3. Run Automated Unit Tests
```bash
python3 test_pipeline.py
```

---

## 📂 File Directory

| File | Purpose |
| :--- | :--- |
| `model.py` | Baseline AI risk scoring model with historical societal bias weights |
| `xai_shap.py` | SHAP feature attribution calculator and counterfactual debiasing engine |
| `blockchain.py` | SHA-256 cryptographic immutable ledger for judicial verdicts and reasoning |
| `judicial_monitor.py` | AI judicial trend analyzer computing Disparate Impact and board alerts |
| `legal_system.py` | Central coordinator orchestrating the 2-level HITL pipeline |
| `demo_cases.py` | Benchmark cases (High vs Low AI bias) and historical judicial seeding data |
| `app.py` | Complete Streamlit web application with all 4 interactive views |
| `run_cli_demo.py` | End-to-end command-line execution demo |
| `test_pipeline.py` | Unit tests verifying mathematical bounds, XAI, blockchain, and auditing |

---

## 🧪 COMPAS data mode (current default)

The project now runs entirely on the ProPublica COMPAS dataset (`compas-scores-two-years.csv`, included):

- **Model:** `compas_loader.py` fits the linear risk model on 5,278 real defendants (African-American and Caucasian, after the standard ProPublica filters). Fitted weights are cached in `compas_weights.json`.
- **Demo cases:** `compas_cases.py` picks four real COMPAS defendants, identified only by COMPAS `id` (names are never used). One pair is a *counterfactual twin*: same age, priors and charge, different group, and COMPAS scored them differently.
- **Judicial history:** Real COMPAS defendants are assigned to two **simulated** judges (A: equitable, B: biased pattern). COMPAS has no judge data, so judges and written reasoning are necessarily simulated.
- **Groups:** `Marginalized` = African-American, `General` = Caucasian (see `RACE_MAP` in `compas_loader.py`). There is no caste information in COMPAS.
- **Inactive inputs:** income, community ties, bail history and misdemeanor count do not exist in COMPAS and have weight 0. `prior_felonies` means the total prior count.
- **Fallback:** if the CSV is missing, the project falls back to the original hand-written weights and cases.
- **Bias threshold:** 5.0 points in COMPAS mode (10.0 in fallback mode).

Data source: https://github.com/propublica/compas-analysis

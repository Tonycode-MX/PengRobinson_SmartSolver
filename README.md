# PengRobinson_SmartSolver

This project was developed within the framework of the **Verano Delfín 2026** research program. The core objective of this repository is to provide a smart tool that integrates Artificial Intelligence (AI) agents capable of orchestrating backend functions to solve complex thermodynamic problems through a conversational chatbot interface.

By leveraging the **Peng-Robinson Equation of State**, the application allows users to input thermodynamic problems related to various system changes, specifically:
* Adiabatic processes
* Isochoric processes
* Isothermal processes
* Isobaric processes

The AI agent interprets the natural language prompt, selects the appropriate mathematical models, and returns detailed technical insights. The solver's outputs include:
* The initial and final compressibility factors ($Z$).
* Thermodynamic residual properties.
* An automated plot illustrating the system's behavior and state changes throughout the process.

This tool aims to bridge the gap between complex chemical engineering calculations and intuitive user interfaces, making thermodynamic analysis faster and more accessible.



## Repository Structure

```text
PengRobinson_SmartSolver/
├── .github/workflows/       # CI/CD desktop installers (Debian 13 .deb, Windows Setup, macOS .dmg)
├── assets/                  # Application icons (.png, .ico, .icns)
├── backend/                 # Backend logic, calculations, and AI integration
│   ├── agents/              # Dynamic multi-provider AI agents (Groq, Gemini, OpenAI, Claude)
│   │   ├── __init__.py
│   │   ├── llm_setup.py
│   │   ├── orchestrator.py
│   │   └── thermo_specialist.py
│   ├── grapher/             # Interactive Plotly visualization module
│   │   └── processes_plot.py
│   ├── thermo_core/         # Core Peng-Robinson EOS equations and processes
│   │   ├── eos.py
│   │   └── processes.py
│   ├── utils/               # Helper functions, BYOK config manager, callbacks & paths
│   │   ├── callbacks.py
│   │   ├── config_manager.py
│   │   ├── conversions.py
│   │   └── path.py
│   └── main.py              # Desktop application & FastAPI entry point (pywebview + fallback)
├── environment/             # Python dependency specification
│   └── requirements.txt
├── packaging/               # PyInstaller spec & native installer scripts (.deb, Inno Setup)
│   ├── pr-smartsolver.spec
│   ├── debian/build_deb.sh
│   └── windows/installer.iss
├── index.html               # Web UI served inside the native desktop window
├── .gitignore               # Specifies files to exclude from version control
└── README.md                # Project documentation and usage instructions
```

## Desktop Installers (Ready to Use)

GitHub Actions automatically builds native desktop installers for every push to `app_desktop` (with **zero bundled API keys** — each user adds their own key locally via the in-app **API Keys & Modelos** dropdown):

* **Debian 13 (Trixie):** Download `pr-smartsolver_2.1.0_amd64.deb` and install with:
  ```bash
  sudo apt install ./pr-smartsolver_2.1.0_amd64.deb
  ```
  Then open **PR-SmartSolver** directly from your Applications menu (or run `pr-smartsolver`).
* **Windows:** Download and run `PR-SmartSolver-Setup-2.1.0.exe` (creates Desktop and Start Menu shortcuts).
* **macOS:** Download `PR-SmartSolver-2.1.0-macOS.dmg` and drag **PR-SmartSolver.app** into **Applications**.


## Virtual Environment Setup

Inside the `environment/` directory, you will find the `requirements.txt` file. This file contains the exported dependencies necessary to replicate the environment and run the code in this repository.

To set up the environment, we recommend using Python's built-in `venv` module. Open your terminal, navigate to the `PengRobinson_SmartSolver/` main directory, and follow these steps:

### 1. Create the virtual environment
Create a new virtual environment named `PR_SS_env` by running:

```bash
python -m venv PR_SS_env
```

### 2. Activate the environment

On Windows:

```bash
PR_SS_env\Scripts\activate
```

On macOS and Linux:

```bash
source PR_SS_env/bin/activate
```

### 3. Install the exported dependencies
Once the environment is activated (you should see (PR_SS_env) at the beginning of your terminal prompt), install the required packages from the exported file:

```bash
pip install -r environment/requirements.txt
```

### Deactivating the Environment
When you are done working on the solver or need to switch environments, you can simply deactivate it by running:

```bash
deactivate
```




## Running the Application

To run the program, you need to start the backend process first and then launch the frontend interface. Follow these steps:

### 1. Navigate to the Root Directory
Open your terminal (ensuring your Conda or virtual environment is already activated) and navigate to the main project folder:

```bash
cd PengRobinson_SmartSolver/
```

### 2. Run the Backend Script
Execute the main Python script located in the `backend/` directory:

```bash
python backend/main.py
```
*Note: Keep the terminal open and wait for the validation messages confirming that the backend is running properly.*

### 3. Open the Interface
The backend automatically opens your default web browser at `http://127.0.0.1:8000` (serving `index.html`). If it does not open automatically, navigate manually to:
```text
http://127.0.0.1:8000
```
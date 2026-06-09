# FinSight AI - Virtual Environment Setup

## Quick Start

### 1. Activate the Virtual Environment

**Windows PowerShell:**
```powershell
.\venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**
```cmd
.\venv\Scripts\activate.bat
```

**Linux/Mac:**
```bash
source venv/bin/activate
```

### 2. Verify Installation

```powershell
python --version  # Should show Python 3.10+
pip list          # Should show numpy and other installed packages
```

### 3. Deactivate

```powershell
deactivate
```

## Installing Dependencies

The virtual environment already has the core dependencies installed. To add more:

```powershell
# Activate venv first
.\venv\Scripts\Activate.ps1

# Install from requirements.txt
pip install -r requirements.txt

# Or install individual packages
pip install transformers torch
```

## Current Dependencies

- **numpy** (>=1.20.0) - Core numerical computing

### Optional Dependencies (commented in requirements.txt)

- **transformers** - For real HuggingFace models (replace dummy LM)
- **torch** - PyTorch for neural networks
- **sentencepiece** - Tokenization for transformers
- **nltk** - Advanced NLP features
- **spacy** - Entity recognition, POS tagging

### Development Dependencies (commented in requirements.txt)

- **pytest** - Testing framework
- **mypy** - Type checking
- **black** - Code formatting
- **flake8** - Linting

## Testing the News Encoder

```powershell
# Activate venv
.\venv\Scripts\Activate.ps1

# Navigate to news pipeline
cd "news pipeline"

# Run tests
python test_news_encoder.py
```

## Project Structure

```
FinSight_AI/
├── venv/                          # Virtual environment (gitignored)
├── anotherbranchplsignore.venv/   # Old venv (gitignored)
├── news pipeline/                 # News encoder module
│   ├── __init__.py
│   ├── data_models.py
│   ├── lm_backbone.py
│   ├── article_encoder.py
│   ├── window_aggregator.py
│   ├── news_encoder.py
│   ├── test_news_encoder.py
│   └── README.md
├── .gitignore                     # Git ignore rules
├── requirements.txt               # Python dependencies
└── VENV_SETUP.md                  # This file
```

## Troubleshooting

### PowerShell Execution Policy Error

If you see an error about execution policies when activating:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Virtual Environment Not Found

Recreate it:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Module Not Found Error

Make sure you're in the correct directory and venv is activated:

```powershell
# Check current directory
pwd

# Should be in FinSight_AI root or news pipeline folder
cd "C:\Users\20231370\Desktop\uni\Y2\Honors\Y2\FinSight_AI"

# Activate venv
.\venv\Scripts\Activate.ps1
```

## Updating Dependencies

```powershell
# Activate venv
.\venv\Scripts\Activate.ps1

# Update pip
python -m pip install --upgrade pip

# Update all packages
pip install --upgrade -r requirements.txt

# Freeze current versions
pip freeze > requirements-frozen.txt
```

## Creating a New Virtual Environment

If you need to start fresh:

```powershell
# Remove old venv
Remove-Item -Recurse -Force venv

# Create new one
python -m venv venv

# Activate
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

## Git Configuration

The `.gitignore` file is configured to ignore:
- `venv/` (current virtual environment)
- `anotherbranchplsignore.venv/` (old virtual environment)
- All common Python artifacts (`__pycache__/`, `*.pyc`, etc.)
- Data files and model checkpoints
- IDE configurations

Never commit virtual environments to git!

## Next Steps

1. **For development**: Uncomment dev dependencies in `requirements.txt` and install
2. **For production**: Uncomment transformer dependencies when ready to use real models
3. **For deployment**: Create a `requirements-frozen.txt` with exact versions

---

**Virtual environment is ready!** The news encoder module is fully functional with just numpy.

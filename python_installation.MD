# Python 3.13 Installation on macOS — Troubleshooting Guide

A complete summary of steps taken to install Python 3.13 on macOS (Intel Mac, OS X 26).

---

## System Info

- **Machine:** Intel Mac (HOMEBREW_PREFIX: `/usr/local`)
- **OS:** macOS 26 (Tahoe)
- **Shell:** bash (needs migration to zsh)
- **Goal:** Install Python 3.13 and set it as default

---

## What Was Tried

### Attempt 1: pyenv

**Steps:**
```bash
brew install pyenv
pyenv install 3.11.9
```

**Issues encountered:**
- `ModuleNotFoundError: No module named 'readline'`
- `ModuleNotFoundError: No module named '_ssl'`
- `BUILD FAILED (OS X 26.3.1 using python-build 2.6.26)`
- `~/.pyenv/versions/` was empty — build silently failed

**Root cause:** pyenv builds Python from source. On macOS 26 (very new OS), OpenSSL and readline libraries weren't being linked correctly during compilation.

**Fix attempted (did not fully resolve):**
```bash
LDFLAGS="-L$(brew --prefix openssl)/lib -L$(brew --prefix readline)/lib" \
CPPFLAGS="-I$(brew --prefix openssl)/include -I$(brew --prefix readline)/include" \
CONFIGURE_OPTS="--with-openssl=$(brew --prefix openssl)" \
pyenv install 3.11.9
```

**Decision:** Abandoned pyenv in favor of Homebrew.

---

### Attempt 2: Homebrew (brew install python@3.13)

```bash
brew install python@3.13
```

**Issue:** Took 13 minutes 32 seconds to build from source.

**Root cause:** Homebrew's `CELLAR` was set to `/usr/local/Homebrew/Cellar` instead of the standard `/usr/local/Cellar`, so Homebrew couldn't use pre-built binary bottles and had to compile from source.

**Installation succeeded**, but `python3 --version` still showed `3.8.10`.

---

## Root Causes Identified

### 1. Wrong shell (bash instead of zsh)
All PATH fixes were written to `~/.zshrc`, but the terminal was running **bash**, which ignores `~/.zshrc`. Bash uses `~/.bash_profile` or `~/.bashrc` instead.

### 2. Broken symlink chain
```
/usr/local/bin/python3 
  → /usr/local/bin/python3.13 
    → ../Homebrew/Cellar/python@3.13/3.13.12_1/bin/python3.13  ❌ (wrong path)
```
The actual binary was at `/usr/local/Cellar/...` but the symlink pointed to `/usr/local/Homebrew/Cellar/...`.

### 3. Hardcoded CELLAR path in compiled binary
Python was compiled with `/usr/local/Homebrew/Cellar` hardcoded for its framework:
```
dyld: Library not loaded: /usr/local/Homebrew/Cellar/python@3.13/.../Python
```

---

## Final Fixes

### Fix 1: Resolve the CELLAR symlink mismatch
```bash
sudo ln -sf /usr/local/Cellar /usr/local/Homebrew/Cellar
```
This makes `/usr/local/Homebrew/Cellar` point to `/usr/local/Cellar` so Python finds its framework.

### Fix 2: Clean up ~/.zshrc
Remove broken pyenv lines and duplicates. Final `~/.zshrc` should be:
```bash
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
export PATH="/usr/local/opt/python@3.13/libexec/bin:$PATH"
export HOMEBREW_CELLAR=/usr/local/Cellar
```

### Fix 3: Switch from bash to zsh
```bash
chsh -s /bin/zsh
```
Then open a **new terminal window**. The `~/.zshrc` settings will now load correctly.

### Fix 4: Verify Python 3.13 works
```bash
python3 --version   # Should show Python 3.13.12
pip3 --version
```

### Fix 5: Recreate the virtualenv (if needed)
The old virtualenv was built against Python 3.8 and no longer works:
```bash
cd /Users/vijay/Documents/code/private-docs-ai
python3 -m venv privatedocenv
source privatedocenv/bin/activate
```

---

## Homebrew Doctor Warnings (and what to do)

| Warning | Action |
|--------|--------|
| CELLAR path mismatch | Fixed by `sudo ln -sf /usr/local/Cellar /usr/local/Homebrew/Cellar` |
| Unbrewed `libomp.dylib` | Safe to ignore (likely from PyTorch/data science tools) |
| Node.js headers in `/usr/local/include` | Safe to ignore |
| Prefix not `/opt/homebrew` | Expected on Intel Macs — nothing to fix |

---

## Key Concepts Learned

### What is zsh?
zsh (Z Shell) is the default terminal shell on macOS since 2019 (Catalina+). It replaced bash. Configuration lives in `~/.zshrc`.

### What is ~/.zshrc?
A startup config file for zsh. It runs automatically every time a new terminal opens. Used to set PATH, aliases, and environment variables.

### What is PATH?
An environment variable that tells your shell where to look for programs. When you type `python3`, the shell searches each directory in PATH in order and runs the first match found.

### Why use Homebrew over pyenv for macOS?
- Homebrew ships pre-built binaries tuned for macOS
- pyenv compiles from source — prone to breakage on new macOS versions
- For multiple Python versions side-by-side, pyenv is useful — but requires proper OpenSSL/readline setup

---

## Final Working Setup

| Component | Value |
|-----------|-------|
| Python version | 3.13.12 |
| Installed via | Homebrew |
| Binary location | `/usr/local/Cellar/python@3.13/3.13.12_1/bin/python3.13` |
| Shell | zsh |
| Shell config | `~/.zshrc` |
| Homebrew prefix | `/usr/local` (Intel Mac standard) |
| Homebrew Cellar | `/usr/local/Cellar` |
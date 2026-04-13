---
title: Web Automation OpenEnv
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: docker
python_version: 3.10
app_port: 7860
---

# Web Automation OpenEnv Environment

Production-ready OpenEnv with 3 web automation tasks (easy, medium, hard). AI agents learn to fill forms, handle validation, and navigate dynamic fields.

## Features

- **Task 1 (Easy)**: Contact Form - Simple 3-field form with email validation
- **Task 2 (Medium)**: Registration Form - 3-step form with password strength and terms checkbox
- **Task 3 (Hard)**: Dynamic Form - Conditional fields, verification code, and dropdown selection

## Installation

```bash
pip install -r requirements.txt
```

## Running Inference

```bash
python3 inference.py
```

## Environment Specification

See `openenv.yaml` for full specification.

## License
 MIT
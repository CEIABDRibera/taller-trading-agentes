#!/usr/bin/env bash
set -e
pip install --upgrade pip
pip install -r requirements.txt
[ -f .env ] || cp .env.example .env

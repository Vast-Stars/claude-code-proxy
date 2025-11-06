NPROC ?= 16


format:
	ruff check --fix && ruff format


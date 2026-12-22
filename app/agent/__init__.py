"""Minimal agent layer (Phase 17): a bounded tool-calling loop over the deterministic financial tools.

tools.py    document context, the three data tools, the validated registry
findings.py submit_findings schema and the deterministic validation of the model's findings
loop.py     the bounded loop (turns, tool calls, soft deadline, trace)
schemas.py  request / response models
api.py      POST /agent/assess
"""

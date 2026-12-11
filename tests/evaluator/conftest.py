"""Fixtures shared by the migrated evaluator test modules.

The evaluator's tests imported these fixtures from one test module into another; pytest shares
fixtures through conftest.py instead. `user_dir` is autouse: every evaluator test writes its own
interaction types into a temporary folder, never into the current folder's configs/user.
"""

from test_adapters import mjcf
from test_apply import page_report
from test_library import user_dir
from test_metrics_page import report
from test_physics_export_page import blocks

__all__ = ["mjcf", "page_report", "report", "user_dir", "blocks"]

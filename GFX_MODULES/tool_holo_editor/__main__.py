"""python GFX_MODULES/tool_holo_editor [base_pattern]  -> opens the holo pattern editor."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # GFX_MODULES

from tool_holo_editor import main  # noqa: E402

main()

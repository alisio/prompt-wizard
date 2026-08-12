"""Prompt Wizard — iterative prompt refinement engine.

Prompt Wizard refines system prompts through an automated loop:
implementer generates candidate prompts, reviewer scores them,
and the best one is selected once the target score is met.
"""

__version__ = "0.1.0"
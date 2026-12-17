"""GeoValidate: automated CAD geometry validation with rules and machine learning."""

__version__ = "0.1.0"

# The defect classes the prototype knows about (Section 15.2 of the design).
DEFECT_TYPES = [
    "thin_wall",
    "missing_draft",
    "hole_near_edge",
    "sharp_internal_corner",
    "open_shell",
]
CLASSES = ["valid"] + DEFECT_TYPES

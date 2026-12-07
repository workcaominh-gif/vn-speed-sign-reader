"""What the sign reader can say, and how the Vietnamese sign dataset's classes map onto it. Standard library only.

Classes of the reader (a crop of one detected sign in, one of these out):
  "other"            not a speed-limit sign (any other sign, or not a sign at all)
  "10" ... "120"     a maximum-speed sign (Vienna convention P.127: red ring, black digits) with that number, km/h
  "end"              end of a maximum-speed limit (DP.134: black diagonal band over the number)
Prohibition signs (no stopping / no parking) are NOT in this 14-class reader (adding them cost 3.7 points of speed-limit
accuracy): a second tiny reader, ProhibitionReader (prohibition.py), classifies the same crop into PROHIBITION_CLASSES.
Vietnam also uses 5 and 15 km/h signs; the training data has none, so they read as "other" (a stated limit).
"""

from __future__ import annotations

LIMITS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120)
CLASSES = ("other", *[str(v) for v in LIMITS], "end")
OTHER = 0
END = len(CLASSES) - 1

# star092304/Traffic-sign-detection-VietNam (82 classes, YOLO format) -> reader class name
VN_SPEED_CLASS_IDS = {
    57: "10",
    61: "20",
    62: "30",
    2: "40",
    39: "50",
    12: "60",
    40: "70",
    41: "80",
    63: "90",
    58: "100",
    59: "110",
    60: "120",
    78: "end",  # "End of 50km/h speed limit"
}
# Prohibition signs of that set (classid.xlsx: 23 Cam dung, do xe; 24 Cam do xe; 66 ... ngay le; 67 ... ngay chan).
# The set has no separate "no stopping" sign, so there is no such class.
VN_PROHIBITION_CLASS_IDS = {23: "no_stop_no_park", 24: "no_park", 66: "no_park_odd", 67: "no_park_even"}
PROHIBITION_CLASSES = ("other", "no_stop_no_park", "no_park", "no_park_odd", "no_park_even")
# Label space of the prepared crops (prepare.py / synth.py): the 14 speed classes, then the 4 prohibition signs
# (indices 14-17; the crops built before this change also have an empty index 18).
PREPARED_CLASSES = (*CLASSES, *PROHIBITION_CLASSES[1:])
# Classes of that set that are not road signs at all (traffic lights); kept out of the "other" training crops.
VN_NOT_SIGNS = {54, 55}


def class_index(name: str) -> int:
    return CLASSES.index(name)


def prepared_index(name: str) -> int:
    return PREPARED_CLASSES.index(name)


def limit_of(name: str) -> int | None:
    """Speed in km/h for a limit class, None for "other" and "end"."""
    return int(name) if name.isdigit() else None


def vn_reader_class(vn_class_id: int) -> str:
    """Name in PREPARED_CLASSES ("other" for every sign that is neither a speed nor a prohibition sign)."""
    return VN_SPEED_CLASS_IDS.get(vn_class_id) or VN_PROHIBITION_CLASS_IDS.get(vn_class_id, "other")

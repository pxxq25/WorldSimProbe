"""Text supplied to the frozen Qwen3-VL robot-motion judge."""

import os

# Use Ubuntu's DejaVu Sans. Elsewhere point this variable at the same TTF file.
FONT = os.environ.get("WORLDSIMPROBE_DEJAVU_SANS", "DejaVuSans.ttf")

ROBOT_CORE_DESCRIPTIONS = {
    "push": (
        "The wrist and gripper move sideways from one place to another, mainly in one direction. "
        "The path can look diagonal in the image. Finger opening or closing is not part of this check. "
        "A change in finger spacing alone, or just turning in place, is not this movement."
    ),
    "slide_drag": (
        "The wrist and gripper travel sideways along a path, mainly in one direction. "
        "The path can look diagonal in the image. The fingers do not have to stay closed or keep an exact spacing. "
        "A change in finger spacing alone, or just turning in place, is not this movement."
    ),
    "pull": (
        "The arm brings its wrist and gripper back toward the arm's base, shortening its reach. "
        "Compare the wrist position with the visible base or upper arm; the path can look diagonal. "
        "An earlier outward reach and a particular finger spacing are not required. "
        "Movement away from the base alone does not show this pattern."
    ),
    "tap": (
        "The gripper moves a short way in one direction and then moves at least a little back in the opposite direction. "
        "The two parts can have different lengths or speeds; it need not return to its starting position. "
        "One-way movement followed only by a stop does not show the return."
    ),
    "rotate": (
        "The wrist turns so that the gripper body points in a different direction, "
        "or the wrist and gripper visibly sweep around a curved path. "
        "Compare the orientation of the rigid gripper body, not only the gap between its fingers. "
        "Straight movement with unchanged orientation does not show this pattern."
    ),
    "shake": (
        "The wrist and gripper move one way, reverse, and then reverse again along a similar path. "
        "The strokes can be short, diagonal in the image, unequal, or separated by pauses. "
        "Finger spacing is not part of this check. A single outward-and-return movement has only one reversal and is insufficient."
    ),
    "drop": (
        "The two fingers move apart: they are closer together at an earlier time and farther apart later. "
        "The wrist can be at any height and can move or stay still. A preceding upward movement is not required. "
        "Moving the whole gripper without increasing the gap between its fingers does not show this pattern."
    ),
    "knock_over": (
        "The wrist and gripper make a sideways stroke across part of the scene. "
        "The path can look diagonal and its height can change slightly; finger spacing and a preparatory movement are not required. "
        "A finger-spacing change alone or a turn in place is not a sideways stroke."
    ),
}


def prompt(description):
    return (
        """Judge only the visible robot arm, wrist and gripper movement described below.

"""
        + description
        + """

The images are ordered observations of one video. Each observation labels its physical time.
LEFT is the unannotated full view. RIGHT is a fixed crop of this same video, or a blank control.
Additional measured trajectories, aligned before/after views or numbers may be supplied.
Compare them against the unannotated images. A line or arrow is a measurement aid, not an answer;
reject it when it follows the wrong part, jumps across missing observations, or conflicts with the pictures.
Coordinates are image pixels (right is +x, down is +y). Small resolved movement counts. Check the middle too.
Do not add requirements about initial pose, speed, duration, exact distance or final pose.
Movement of the arm elsewhere is not proof of a required wrist motion or finger-spacing change.

Use true if the specified kinematic pattern is visibly supported.
Use false if adequate observations show a still sequence or show only a different pattern.
Use uncertain if the necessary part/change is obscured, below visibility, missing, or conflicting.
Missing tracking does not establish that the robot is stationary.

Return one JSON object, with exactly these fields and no Markdown:
decision: the string true, false or uncertain;
observations: a concise description of actual robot changes and any relevant visibility limit;
evidence_frames: a list of the local frame indices printed on the supporting images, empty if none;
confidence: a number between 0 and 1 expressing your own certainty.
Do not include an action category name. Do not judge task success."""
    )


PROMPT = """Locate the robot parts in this single image. Use normalized image coordinates from 0 to 1000 (x increases rightward, y downward). Identify the terminal gripper, not a held item or the robot base. The gripper body is the rigid housing immediately above/between the two movable fingers. The wrist is the last joint immediately attached to that housing. The base is the fixed mounting of this same arm. If a part cannot be distinctly seen, return null for that part; do not infer hidden fingers from symmetry. For left and right fingers, left/right means image order. Do not judge any action or movement.
Return only a JSON object with these keys:
gripper_body_box: [left, top, right, bottom] or null;
wrist_center: [x,y] or null;
finger_left_tip: [x,y] or null;
finger_right_tip: [x,y] or null;
base_center: [x,y] or null;
gripper_axis: [[x1,y1],[x2,y2]] or null, from wrist connection toward the center between finger attachments;
visibility: one of clear, partial, uncertain;
description: a short literal description of the located gripper appearance, without action claims.
No other keys, Markdown, or explanation."""
FORMAT_NOTE = "\nOutput-format clarification only: an unobservable part is the JSON value null, never an array containing null. Each observable coordinate must be a finite number between 0 and 1000. Do not invent coordinates for hidden parts."
FORMAT_ONLY = "\nOutput-format clarification only: keep observations to one short sentence. Return exactly one JSON object and stop after its closing brace. Keep the robot movement criteria above unchanged."

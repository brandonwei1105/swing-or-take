"""All tunable settings live here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
WEB = ROOT / "web"

# Divides wOBA to give runs. It varies a little by season (see the FanGraphs Guts page).
# It only sets the unit; it never flips a swing/take verdict.
WOBA_SCALE = 1.2
WALK_WOBA = 0.69

# If swing and take differ by less than this many runs, either choice is fine.
TOSS_UP = 0.015

PITCH_MAP = {
    "FF": "FF", "FA": "FF", "SI": "SI", "FT": "SI", "FC": "FC",
    "SL": "SL", "ST": "ST", "SV": "ST",
    "CU": "CU", "KC": "CU", "CS": "CU",
    "CH": "CH", "FS": "FS", "FO": "FS", "SC": "CH",
}
PITCH_TYPES = ["FF", "SI", "FC", "SL", "ST", "CU", "CH", "FS"]
PITCH_GROUP = {"FF": 0, "SI": 0, "FC": 0, "SL": 1, "ST": 1, "CU": 1, "CH": 2, "FS": 2}

WHIFF = {"swinging_strike", "swinging_strike_blocked", "foul_tip"}
FOUL = {"foul"}
IN_PLAY = {"hit_into_play"}
CALLED = {"called_strike"}
BALL = {"ball", "blocked_ball"}

# Half-width of the zone in feet: half the plate (8.5 in) plus the radius of the ball.
ZONE_HALF = 0.83

# From 2026, Statcast's sz_top / sz_bot follow the ABS zone: fixed shares of the hitter's height.
ABS_FROM, ABS_TOP, ABS_BOT = 2026, 0.535, 0.27

COLUMNS = [
    "game_pk", "game_date", "game_year", "game_type", "at_bat_number", "pitch_number",
    "batter", "stand", "p_throws", "balls", "strikes", "pitch_type", "release_speed",
    "pfx_x", "pfx_z", "plate_x", "plate_z", "sz_top", "sz_bot", "description", "events",
    "estimated_woba_using_speedangle", "woba_value", "woba_denom",
]
# Stored for planned features (base-out state, bat tracking); the current model does not use them.
EXTRA = ["outs_when_up", "on_1b", "on_2b", "on_3b", "pitcher", "bat_speed", "swing_length",
         "attack_angle", "vx0", "vy0", "vz0", "ax", "ay", "az", "release_pos_x", "release_pos_z",
          "home_team", "away_team", "inning_topbot"]
